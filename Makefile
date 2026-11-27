CC       ?= gcc
CXX      ?= g++
NVCC     ?= $(shell command -v nvcc 2>/dev/null || echo /opt/cuda/bin/nvcc)
ARCH     ?= sm_86
BUILD    := build

CFLAGS_PORTABLE := -O3 -Wall -Wextra -Werror
CFLAGS_AVX512   := -O3 -mavx512f -mavx512bw -mavx512vbmi -mavx512vnni -mavx512vpopcntdq -Wall -Wextra -Werror
CXXFLAGS_CPP20  := -O3 -std=c++20 -Wall -Wextra -Werror
CUDA_FLAGS      := -O3 -std=c++20 -arch=$(ARCH) --ptxas-options=-v --Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror

.PHONY: all cpu test-cpu check-avx512 cuda check-zero-spill clean

all: cpu

cpu: $(BUILD) $(BUILD)/avx512_a16_blockh4 $(BUILD)/canonical_reduce_cpp20_test

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/avx512_a16_blockh4: kernels/avx512_a16_blockh4.c | $(BUILD)
	$(CC) $(CFLAGS_PORTABLE) $< -lm -o $@

check-avx512: kernels/avx512_a16_blockh4.c | $(BUILD)
	$(CC) $(CFLAGS_AVX512) -c $< -o $(BUILD)/avx512_intrinsics.o
	rm -f $(BUILD)/avx512_intrinsics.o

$(BUILD)/canonical_reduce_cpp20_test: kernels/canonical_hoist_sm86.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS_CPP20) -DSILIQWEN_CANONICAL_HOST_SELFTEST -x c++ $< -lm -o $@

test-cpu: cpu
	./$(BUILD)/avx512_a16_blockh4
	./$(BUILD)/canonical_reduce_cpp20_test

cuda: $(BUILD) $(BUILD)/sm86_a16_blockh4

$(BUILD)/sm86_a16_blockh4: kernels/sm86_a16_blockh4.cu | $(BUILD)
	$(NVCC) $(CUDA_FLAGS) $< -o $@

check-zero-spill:
	@mkdir -p $(BUILD)
	@LOG=$(BUILD)/ptxas_spill.log && \
	$(NVCC) $(CUDA_FLAGS) kernels/sm86_a16_blockh4.cu -o $(BUILD)/sm86_a16_blockh4 >"$$LOG" 2>&1 && \
	$(NVCC) $(CUDA_FLAGS) -DSILIQWEN_P223C_CUDA_SELFTEST -dc -x cu kernels/canonical_hoist_sm86.cuh -o $(BUILD)/canonical_hoist_sm86.o >>"$$LOG" 2>&1 && \
	if grep -E '([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill stores|[1-9][0-9]* bytes spill loads)' "$$LOG"; then \
		echo "ERROR: non-zero spill detected" >&2; \
		exit 1; \
	fi; \
	echo "ZERO_SPILL_VERIFIED=1"; \
	rm -f "$$LOG" $(BUILD)/canonical_hoist_sm86.o

clean:
	rm -f $(BUILD)/avx512_a16_blockh4 $(BUILD)/canonical_reduce_cpp20_test $(BUILD)/sm86_a16_blockh4 $(BUILD)/canonical_hoist_sm86.o $(BUILD)/ptxas_spill.log
	@if [ -d "$(BUILD)" ]; then rmdir "$(BUILD)" 2>/dev/null || true; fi
