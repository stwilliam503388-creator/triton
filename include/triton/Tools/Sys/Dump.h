#ifndef TRITON_TOOLS_SYS_DUMP_H
#define TRITON_TOOLS_SYS_DUMP_H

#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::triton::tools {

inline llvm::raw_ostream &mlirDumps() {
  std::error_code EC;
  static llvm::raw_fd_ostream S(getStrEnv("MLIR_DUMP_PATH"), EC,
                                llvm::sys::fs::CD_CreateAlways);
  static std::error_code OpenEC = EC; // Captured on first (and only) open.
  if (OpenEC) {
    llvm::errs() << "warning: MLIR_DUMP_PATH '" << getStrEnv("MLIR_DUMP_PATH")
                 << "' could not be opened for writing (" << OpenEC.message()
                 << "); dumping to stderr instead\n";
    return llvm::dbgs();
  }
  return S;
}

inline llvm::raw_ostream &mlirDumpsOrDbgs() {
  if (!getStrEnv("MLIR_DUMP_PATH").empty())
    return mlirDumps();
  return llvm::dbgs();
}

} // namespace mlir::triton::tools

#endif
