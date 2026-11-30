SHELL       := /bin/bash
.SHELLFLAGS := -euo pipefail -c
CC          ?= gcc
CXX         ?= g++
NVCC        ?= $(shell command -v nvcc 2>/dev/null || echo /opt/cuda/bin/nvcc)
ARCH        ?= sm_86
CACHE_ROOT  ?= $(if $(XDG_CACHE_HOME),$(XDG_CACHE_HOME),$(HOME)/.cache)
BUILD_DIR   := $(CACHE_ROOT)/siliqwen_build

CFLAGS_PORTABLE := -O3 -Wall -Wextra -Werror
CFLAGS_AVX512   := -O3 -mavx512f -mavx512bw -mavx512vbmi -mavx512vnni -mavx512vpopcntdq -Wall -Wextra -Werror
CXXFLAGS_CPP20  := -O3 -std=c++20 -Wall -Wextra -Werror
CUDA_FLAGS      := -O3 -std=c++20 -arch=$(ARCH) --ptxas-options=-v --Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror -ldl -lpthread
OBJ_NVCCFLAGS   := -arch=$(ARCH) -O3 -std=c++20 --ptxas-options=-v --Werror all-warnings -Xcompiler -fPIC,-Wall,-Wextra,-Werror -DSILIQWEN2_BUILD_OBJ -c
SO_NVCCFLAGS    := -arch=$(ARCH) -O3 -std=c++20 --ptxas-options=-v --Werror all-warnings -shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror -DSILIQWEN2_BUILD_SHARED_SO

V2_BENCH_BIN    := $(BUILD_DIR)/siliqwen2_bench_sm86
V2_KERNEL_OBJ   := $(BUILD_DIR)/siliqwen2_kernels_sm86.o
V2_KERNEL_SO    := $(BUILD_DIR)/libsiliqwen2_kernels.so
V2_CPU_TEST_BIN := $(BUILD_DIR)/siliqwen2_cpu_test

V3_BENCH_BIN    := $(BUILD_DIR)/siliqwen3_bench_sm86
V3_KERNEL_OBJ   := $(BUILD_DIR)/siliqwen3_kernels_sm86.o
V3_KERNEL_SO    := $(BUILD_DIR)/libsiliqwen3_kernels.so
V3_CPU_TEST_BIN := $(BUILD_DIR)/siliqwen3_cpu_test

.PHONY: all cpu test-cpu check-avx512 cuda check-zero-spill v2-cpu v2-bench-build v2-kernel-obj v2-kernel-so v2-test-cpu audit-sass v2-audit-sass v3-cpu v3-bench-build v3-kernel-obj v3-kernel-so v3-test-cpu v3-audit-sass clean

all: cpu v2-cpu v3-cpu

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

cpu: $(BUILD_DIR) $(BUILD_DIR)/avx512_a16_blockh4 $(BUILD_DIR)/canonical_reduce_cpp20_test v2-cpu v3-cpu

$(BUILD_DIR)/avx512_a16_blockh4: kernels/avx512_a16_blockh4.c | $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CC) $(CFLAGS_PORTABLE) $< -lm -o $@

check-avx512: kernels/avx512_a16_blockh4.c | $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CC) $(CFLAGS_AVX512) -c $< -o "$(BUILD_DIR)/avx512_intrinsics.o"
	rm -f "$(BUILD_DIR)/avx512_intrinsics.o"

$(BUILD_DIR)/canonical_reduce_cpp20_test: kernels/canonical_hoist_sm86.cuh | $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS_CPP20) -DSILIQWEN_CANONICAL_HOST_SELFTEST -x c++ $< -lm -o $@

v2-cpu: $(BUILD_DIR) kernels/siliqwen2_arena.hpp
	printf '#include "siliqwen2_arena.hpp"\nint main() { return 0; }\n' | CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS_CPP20) -I. -Ikernels -x c++ - -lm -ldl -lpthread -o $(V2_CPU_TEST_BIN)

v3-cpu: $(BUILD_DIR) kernels/siliqwen3_arena.hpp
	printf '#include "siliqwen3_arena.hpp"\nint main() { return siliqwen3::run_arena_cpu_selftest(); }\n' | CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS_CPP20) -I. -Ikernels -x c++ - -lm -ldl -lpthread -o $(V3_CPU_TEST_BIN)

test-cpu: cpu
	CUDA_VISIBLE_DEVICES="" "$(BUILD_DIR)/avx512_a16_blockh4"
	CUDA_VISIBLE_DEVICES="" "$(BUILD_DIR)/canonical_reduce_cpp20_test"
	CUDA_VISIBLE_DEVICES="" "$(V2_CPU_TEST_BIN)"
	CUDA_VISIBLE_DEVICES="" "$(V3_CPU_TEST_BIN)"

v2-bench-build: $(BUILD_DIR) kernels/siliqwen2_arena.hpp kernels/siliqwen2_kernels_sm86.cu kernels/siliqwen2_bench_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(CUDA_FLAGS) -I. -Ikernels kernels/siliqwen2_bench_sm86.cu -o $(V2_BENCH_BIN) 2>&1 | tee "$(BUILD_DIR)/v2_ptxas_bench.log"

v2-kernel-obj: $(BUILD_DIR) kernels/siliqwen2_arena.hpp kernels/siliqwen2_kernels_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(OBJ_NVCCFLAGS) -I. -Ikernels kernels/siliqwen2_kernels_sm86.cu -o $(V2_KERNEL_OBJ) 2>&1 | tee "$(BUILD_DIR)/v2_ptxas_obj.log"

v2-kernel-so: $(BUILD_DIR) kernels/siliqwen2_arena.hpp kernels/siliqwen2_kernels_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(SO_NVCCFLAGS) -I. -Ikernels kernels/siliqwen2_kernels_sm86.cu -o $(V2_KERNEL_SO) 2>&1 | tee "$(BUILD_DIR)/v2_ptxas_so.log"

v2-test-cpu: v2-cpu v2-bench-build
	CUDA_VISIBLE_DEVICES="" timeout -k 5 60 "$(V2_CPU_TEST_BIN)"
	CUDA_VISIBLE_DEVICES="" timeout -k 5 60 "$(V2_BENCH_BIN)" --cpu-selftest

cuda: $(BUILD_DIR) $(BUILD_DIR)/sm86_a16_blockh4 v2-bench-build v2-kernel-obj v2-kernel-so

$(BUILD_DIR)/sm86_a16_blockh4: kernels/sm86_a16_blockh4.cu | $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(CUDA_FLAGS) $< -o $@

check-zero-spill: $(BUILD_DIR)
	@LOG="$(BUILD_DIR)/ptxas_spill.log" && \
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(CUDA_FLAGS) kernels/sm86_a16_blockh4.cu -o "$(BUILD_DIR)/sm86_a16_blockh4" >"$$LOG" 2>&1 && \
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(CUDA_FLAGS) -DSILIQWEN_P223C_CUDA_SELFTEST -dc -x cu kernels/canonical_hoist_sm86.cuh -o "$(BUILD_DIR)/canonical_hoist_sm86.o" >>"$$LOG" 2>&1 && \
	if grep -E '([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill stores|[1-9][0-9]* bytes spill loads)' "$$LOG"; then \
		echo "ERROR: non-zero spill detected" >&2; \
		exit 1; \
	fi; \
	echo "ZERO_SPILL_VERIFIED=1"; \
	rm -f "$$LOG" "$(BUILD_DIR)/canonical_hoist_sm86.o"

audit-sass: v2-bench-build v2-kernel-obj v2-kernel-so
	@echo "=== Checking sm_86 <=48 regs, 0 B stack, 0 B spill, 0 LDL/STL across bench, .o, AND .so ==="
	@cuobjdump --dump-sass "$(V2_BENCH_BIN)" > "$(BUILD_DIR)/v2_bench.sass"
	@cuobjdump -res-usage "$(V2_BENCH_BIN)" > "$(BUILD_DIR)/v2_bench_res.txt"
	@cuobjdump --dump-sass "$(V2_KERNEL_OBJ)" > "$(BUILD_DIR)/v2_obj.sass"
	@cuobjdump -res-usage "$(V2_KERNEL_OBJ)" > "$(BUILD_DIR)/v2_obj_res.txt"
	@cuobjdump --dump-sass "$(V2_KERNEL_SO)" > "$(BUILD_DIR)/v2_so.sass"
	@cuobjdump -res-usage "$(V2_KERNEL_SO)" > "$(BUILD_DIR)/v2_so_res.txt"
	@printf '%s\n' \
	  'import pathlib, re, sys' \
	  'targets = [' \
	  '  ("bench", "$(BUILD_DIR)/v2_ptxas_bench.log", "$(BUILD_DIR)/v2_bench_res.txt", "$(BUILD_DIR)/v2_bench.sass"),' \
	  '  ("obj",   "$(BUILD_DIR)/v2_ptxas_obj.log",   "$(BUILD_DIR)/v2_obj_res.txt",   "$(BUILD_DIR)/v2_obj.sass"),' \
	  '  ("so",    "$(BUILD_DIR)/v2_ptxas_so.log",    "$(BUILD_DIR)/v2_so_res.txt",    "$(BUILD_DIR)/v2_so.sass"),' \
	  ']' \
	  'ok = True' \
	  'for label, ptx_p, res_p, sa_p in targets:' \
	  '    ptx = pathlib.Path(ptx_p).read_text(encoding="utf-8")' \
	  '    p_regs = [int(m.group(1)) for m in re.finditer(r"Used\s+(\d+)\s+registers", ptx)]' \
	  '    p_st = [m for m in re.finditer(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", ptx)]' \
	  '    res = pathlib.Path(res_p).read_text(encoding="utf-8")' \
	  '    r_regs = [int(m.group(1)) for m in re.finditer(r"REG:(\d+)", res)]' \
	  '    r_st = [int(m.group(1)) for m in re.finditer(r"STACK:(\d+)", res)]' \
	  '    r_loc = [int(m.group(1)) for m in re.finditer(r"LOCAL:(\d+)", res)]' \
	  '    sass = pathlib.Path(sa_p).read_text(encoding="utf-8")' \
	  '    ldl = len(re.findall(r"\b(?:LDL|STL)(?:\.[A-Z0-9]+)?\b", sass))' \
	  '    ptx_ok = bool(p_regs) and len(p_st) == len(p_regs) and max(p_regs, default=999) <= 48 and all(int(m.group(i)) == 0 for m in p_st for i in (1, 2, 3))' \
	  '    res_ok = bool(r_regs) and len(r_st) == len(r_regs) and len(r_loc) == len(r_regs) and max(r_regs, default=999) <= 48 and max(r_st, default=-1) == 0 and max(r_loc, default=-1) == 0' \
	  '    t_ok = ptx_ok and res_ok and ldl == 0' \
	  '    print(f"{label}: kernels={len(r_regs)} ptx_max_reg={max(p_regs, default=-1)} cuobj_max_reg={max(r_regs, default=-1)} max_stack={max(r_st, default=-1)} max_local={max(r_loc, default=-1)} ldl_stl={ldl} ok={t_ok}")' \
	  '    ok = ok and t_ok' \
	  'sys.exit(0 if ok else 1)' | python3 -I -B -
	@echo "ZERO_SPILL_SASS_AUDIT_PASS=1"

v2-audit-sass: audit-sass

v3-bench-build: $(BUILD_DIR) kernels/siliqwen3_arena.hpp kernels/siliqwen3_kernels_sm86.cu kernels/siliqwen3_bench_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(CUDA_FLAGS) -I. -Ikernels kernels/siliqwen3_bench_sm86.cu -o $(V3_BENCH_BIN) 2>&1 | tee "$(BUILD_DIR)/v3_ptxas_bench.log"

v3-kernel-obj: $(BUILD_DIR) kernels/siliqwen3_arena.hpp kernels/siliqwen3_kernels_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(OBJ_NVCCFLAGS) -I. -Ikernels kernels/siliqwen3_kernels_sm86.cu -o $(V3_KERNEL_OBJ) 2>&1 | tee "$(BUILD_DIR)/v3_ptxas_obj.log"

v3-kernel-so: $(BUILD_DIR) kernels/siliqwen3_arena.hpp kernels/siliqwen3_kernels_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(SO_NVCCFLAGS) -I. -Ikernels kernels/siliqwen3_kernels_sm86.cu -o $(V3_KERNEL_SO) 2>&1 | tee "$(BUILD_DIR)/v3_ptxas_so.log"

v3-test-cpu: v3-cpu v3-bench-build
	CUDA_VISIBLE_DEVICES="" timeout -k 5 60 "$(V3_CPU_TEST_BIN)"
	CUDA_VISIBLE_DEVICES="" timeout -k 5 60 "$(V3_BENCH_BIN)" --cpu-selftest

v3-audit-sass: v3-bench-build v3-kernel-obj v3-kernel-so
	@echo "=== Checking V3 sm_86 <=48 regs, 0 B stack, 0 B spill, 0 LDL/STL across bench, .o, AND .so ==="
	@cuobjdump --dump-sass "$(V3_BENCH_BIN)" > "$(BUILD_DIR)/v3_bench.sass"
	@cuobjdump -res-usage "$(V3_BENCH_BIN)" > "$(BUILD_DIR)/v3_bench_res.txt"
	@cuobjdump --dump-sass "$(V3_KERNEL_OBJ)" > "$(BUILD_DIR)/v3_obj.sass"
	@cuobjdump -res-usage "$(V3_KERNEL_OBJ)" > "$(BUILD_DIR)/v3_obj_res.txt"
	@cuobjdump --dump-sass "$(V3_KERNEL_SO)" > "$(BUILD_DIR)/v3_so.sass"
	@cuobjdump -res-usage "$(V3_KERNEL_SO)" > "$(BUILD_DIR)/v3_so_res.txt"
	@printf '%s\n' \
	  'import pathlib, re, sys' \
	  'targets = [' \
	  '  ("bench", "$(BUILD_DIR)/v3_ptxas_bench.log", "$(BUILD_DIR)/v3_bench_res.txt", "$(BUILD_DIR)/v3_bench.sass"),' \
	  '  ("obj",   "$(BUILD_DIR)/v3_ptxas_obj.log",   "$(BUILD_DIR)/v3_obj_res.txt",   "$(BUILD_DIR)/v3_obj.sass"),' \
	  '  ("so",    "$(BUILD_DIR)/v3_ptxas_so.log",    "$(BUILD_DIR)/v3_so_res.txt",    "$(BUILD_DIR)/v3_so.sass"),' \
	  ']' \
	  'ok = True' \
	  'for label, ptx_p, res_p, sa_p in targets:' \
	  '    ptx = pathlib.Path(ptx_p).read_text(encoding="utf-8")' \
	  '    p_regs = [int(m.group(1)) for m in re.finditer(r"Used\s+(\d+)\s+registers", ptx)]' \
	  '    p_st = [m for m in re.finditer(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", ptx)]' \
	  '    res = pathlib.Path(res_p).read_text(encoding="utf-8")' \
	  '    r_regs = [int(m.group(1)) for m in re.finditer(r"REG:(\d+)", res)]' \
	  '    r_st = [int(m.group(1)) for m in re.finditer(r"STACK:(\d+)", res)]' \
	  '    r_loc = [int(m.group(1)) for m in re.finditer(r"LOCAL:(\d+)", res)]' \
	  '    sass = pathlib.Path(sa_p).read_text(encoding="utf-8")' \
	  '    ldl = len(re.findall(r"\b(?:LDL|STL)(?:\.[A-Z0-9]+)?\b", sass))' \
	  '    ptx_ok = bool(p_regs) and len(p_st) == len(p_regs) and max(p_regs, default=999) <= 48 and all(int(m.group(i)) == 0 for m in p_st for i in (1, 2, 3))' \
	  '    res_ok = bool(r_regs) and len(r_st) == len(r_regs) and len(r_loc) == len(r_regs) and max(r_regs, default=999) <= 48 and max(r_st, default=-1) == 0 and max(r_loc, default=-1) == 0' \
	  '    t_ok = ptx_ok and res_ok and ldl == 0' \
	  '    print(f"{label}: kernels={len(r_regs)} ptx_max_reg={max(p_regs, default=-1)} cuobj_max_reg={max(r_regs, default=-1)} max_stack={max(r_st, default=-1)} max_local={max(r_loc, default=-1)} ldl_stl={ldl} ok={t_ok}")' \
	  '    ok = ok and t_ok' \
	  'sys.exit(0 if ok else 1)' | python3 -I -B -
	@echo "V3_ZERO_SPILL_SASS_AUDIT_PASS=1"

clean:
	@test -n "$(BUILD_DIR)"
	rm -f \
	  "$(BUILD_DIR)/avx512_a16_blockh4" \
	  "$(BUILD_DIR)/avx512_intrinsics.o" \
	  "$(BUILD_DIR)/canonical_reduce_cpp20_test" \
	  "$(BUILD_DIR)/sm86_a16_blockh4" \
	  "$(BUILD_DIR)/canonical_hoist_sm86.o" \
	  "$(BUILD_DIR)/ptxas_spill.log" \
	  "$(BUILD_DIR)/siliqwen2_bench_sm86" \
	  "$(BUILD_DIR)/siliqwen2_kernels_sm86.o" \
	  "$(BUILD_DIR)/libsiliqwen2_kernels.so" \
	  "$(BUILD_DIR)/siliqwen2_cpu_test" \
	  "$(BUILD_DIR)/v2_ptxas_bench.log" \
	  "$(BUILD_DIR)/v2_ptxas_obj.log" \
	  "$(BUILD_DIR)/v2_ptxas_so.log" \
	  "$(BUILD_DIR)/v2_bench.sass" \
	  "$(BUILD_DIR)/v2_obj.sass" \
	  "$(BUILD_DIR)/v2_so.sass" \
	  "$(BUILD_DIR)/v2_bench_res.txt" \
	  "$(BUILD_DIR)/v2_obj_res.txt" \
	  "$(BUILD_DIR)/v2_so_res.txt" \
	  "$(BUILD_DIR)/siliqwen3_bench_sm86" \
	  "$(BUILD_DIR)/siliqwen3_kernels_sm86.o" \
	  "$(BUILD_DIR)/libsiliqwen3_kernels.so" \
	  "$(BUILD_DIR)/siliqwen3_cpu_test" \
	  "$(BUILD_DIR)/v3_ptxas_bench.log" \
	  "$(BUILD_DIR)/v3_ptxas_obj.log" \
	  "$(BUILD_DIR)/v3_ptxas_so.log" \
	  "$(BUILD_DIR)/v3_bench.sass" \
	  "$(BUILD_DIR)/v3_obj.sass" \
	  "$(BUILD_DIR)/v3_so.sass" \
	  "$(BUILD_DIR)/v3_bench_res.txt" \
	  "$(BUILD_DIR)/v3_obj_res.txt" \
	  "$(BUILD_DIR)/v3_so_res.txt"
	@if [ -d "$(BUILD_DIR)" ]; then rmdir --ignore-fail-on-non-empty "$(BUILD_DIR)"; fi
