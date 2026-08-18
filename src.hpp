#pragma once
#include "simulator.hpp"
#include <string>

namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  size_t num_rounds = keys.size();

  // V_all persists in SRAM across rounds
  Matrix* V_all = nullptr;

  for (size_t i = 0; i < num_rounds; ++i) {
    auto current_query = rater.GetNextQuery();
    size_t n = i + 1;
    size_t d = current_query->GetColumnNum();

    // ===== Move V[i] to SRAM and append to V_all =====
    gpu_sim.MoveMatrixToSharedMem(values[i]);
    if (V_all == nullptr) {
      V_all = matrix_memory_allocator.Allocate("V_all");
      gpu_sim.Copy(values[i], V_all, Position::kInSharedMemory);
    } else {
      Matrix* V_new = matrix_memory_allocator.Allocate("V_new");
      gpu_sim.Concat(V_all, values[i], V_new, 0, Position::kInSharedMemory);
      gpu_sim.ReleaseMatrix(V_all);
      V_all = V_new;
    }
    gpu_sim.ReleaseMatrix(values[i]);

    // ===== Move V_all to HBM (not needed during QK^T) =====
    gpu_sim.MoveMatrixToGpuHbm(V_all);

    // ===== Build K_all in SRAM from scratch each round =====
    Matrix* K_all = matrix_memory_allocator.Allocate("K_all");
    Matrix* K_copy = matrix_memory_allocator.Allocate("K_copy");
    gpu_sim.Copy(keys[0], K_copy, Position::kInGpuHbm);
    gpu_sim.MoveMatrixToSharedMem(K_copy);
    gpu_sim.Copy(K_copy, K_all, Position::kInSharedMemory);
    gpu_sim.ReleaseMatrix(K_copy);

    for (size_t j = 1; j <= i; ++j) {
      Matrix* K_copy_j = matrix_memory_allocator.Allocate("K_copy_j");
      gpu_sim.Copy(keys[j], K_copy_j, Position::kInGpuHbm);
      gpu_sim.MoveMatrixToSharedMem(K_copy_j);
      Matrix* K_new = matrix_memory_allocator.Allocate("K_new");
      gpu_sim.Concat(K_all, K_copy_j, K_new, 0, Position::kInSharedMemory);
      gpu_sim.ReleaseMatrix(K_all);
      gpu_sim.ReleaseMatrix(K_copy_j);
      K_all = K_new;
    }

    // ===== Compute QK^T using outer products =====
    // Keep Q in HBM, extract columns in HBM, move to SRAM individually
    // This reduces peak SRAM (Q not in SRAM)
    Matrix* QKt = nullptr;

    for (size_t l = 0; l < d; ++l) {
      // Get Q column in HBM
      Matrix* Q_col = matrix_memory_allocator.Allocate("Q_col");
      gpu_sim.GetColumn(current_query, l, Q_col, Position::kInGpuHbm);
      // Move Q_col to SRAM (IO)
      gpu_sim.MoveMatrixToSharedMem(Q_col);

      // Get K column in SRAM (calc - can proceed while Q_col is being moved)
      Matrix* K_col = matrix_memory_allocator.Allocate("K_col");
      gpu_sim.GetColumn(K_all, l, K_col, Position::kInSharedMemory);
      gpu_sim.Transpose(K_col, Position::kInSharedMemory);

      // MatMul waits for Q_col to arrive in SRAM
      Matrix* outer = matrix_memory_allocator.Allocate("outer");
      gpu_sim.MatMul(Q_col, K_col, outer);

      gpu_sim.ReleaseMatrix(Q_col);
      gpu_sim.ReleaseMatrix(K_col);

      if (l == 0) {
        QKt = outer;
      } else {
        Matrix* new_QKt = matrix_memory_allocator.Allocate("QKt_new");
        gpu_sim.MatAdd(QKt, outer, new_QKt);
        gpu_sim.ReleaseMatrix(QKt);
        gpu_sim.ReleaseMatrix(outer);
        QKt = new_QKt;
      }
    }

    // Release Q (in HBM) and K_all
    gpu_sim.ReleaseMatrix(current_query);
    gpu_sim.ReleaseMatrix(K_all);

    // ===== Move V_all back to SRAM =====
    gpu_sim.MoveMatrixToSharedMem(V_all);

    // ===== Exp(QK^T) -> E =====
    Matrix* E = matrix_memory_allocator.Allocate("E");
    gpu_sim.MatExp(QKt, E);
    gpu_sim.ReleaseMatrix(QKt);

    // ===== Build softmax row by row =====
    Matrix* softmax = nullptr;
    for (size_t j = 0; j < n; ++j) {
      Matrix* row = matrix_memory_allocator.Allocate("row");
      gpu_sim.GetRow(E, j, row, Position::kInSharedMemory);

      Matrix* row_sum = matrix_memory_allocator.Allocate("row_sum");
      gpu_sim.Sum(row, row_sum);

      Matrix* sm_row = matrix_memory_allocator.Allocate("sm_row");
      gpu_sim.MatDiv(row, row_sum, sm_row);

      gpu_sim.ReleaseMatrix(row);
      gpu_sim.ReleaseMatrix(row_sum);

      if (j == 0) {
        softmax = matrix_memory_allocator.Allocate("softmax");
        gpu_sim.Copy(sm_row, softmax, Position::kInSharedMemory);
        gpu_sim.ReleaseMatrix(sm_row);
      } else {
        Matrix* new_sm = matrix_memory_allocator.Allocate("new_sm");
        gpu_sim.Concat(softmax, sm_row, new_sm, 0, Position::kInSharedMemory);
        gpu_sim.ReleaseMatrix(softmax);
        gpu_sim.ReleaseMatrix(sm_row);
        softmax = new_sm;
      }
    }

    gpu_sim.ReleaseMatrix(E);

    // ===== Compute answer = softmax * V using full MatMul =====
    Matrix* answer = matrix_memory_allocator.Allocate("answer");
    gpu_sim.MatMul(softmax, V_all, answer);

    gpu_sim.ReleaseMatrix(softmax);

    // ===== Move answer to HBM =====
    gpu_sim.MoveMatrixToGpuHbm(answer);

    gpu_sim.Run(false, &matrix_memory_allocator);
    rater.CommitAnswer(*answer);
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu
