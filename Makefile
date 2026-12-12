CC ?= gcc
CXX ?= g++
MPICC ?= mpicc
ISPC ?= ispc

OPT_COMMON := -O3 -march=native -Wall -Wextra
CFLAGS_BASE := -O2 -Wall -Wextra -std=c11
LDFLAGS := -lm

BUILD_DIR := build
SRC_DIR := src

all: $(BUILD_DIR)/v0_seq \
     $(BUILD_DIR)/v1_autopar_norestrict \
     $(BUILD_DIR)/v1_autopar_restrict \
     $(BUILD_DIR)/v2_openmp \
     $(BUILD_DIR)/v3_ispc \
     $(BUILD_DIR)/v4_pthreads \
     $(BUILD_DIR)/v5_mpi

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/v0_seq: $(SRC_DIR)/v0_seq.c $(SRC_DIR)/common.c $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(CC) $(OPT_COMMON) -std=c11 $(SRC_DIR)/v0_seq.c $(SRC_DIR)/common.c -o $@ $(LDFLAGS)

$(BUILD_DIR)/v0_seq_pg: $(SRC_DIR)/v0_seq.c $(SRC_DIR)/common.c $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_BASE) -pg $(SRC_DIR)/v0_seq.c $(SRC_DIR)/common.c -o $@ $(LDFLAGS)

$(BUILD_DIR)/v1_autopar_norestrict: $(SRC_DIR)/v1_autopar.c $(SRC_DIR)/common.c $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(CC) $(OPT_COMMON) -std=c11 -ftree-parallelize-loops=4 -fopt-info-loop -fopt-info-vec-missed $(SRC_DIR)/v1_autopar.c $(SRC_DIR)/common.c -o $@ $(LDFLAGS)

$(BUILD_DIR)/v1_autopar_restrict: $(SRC_DIR)/v1_autopar.c $(SRC_DIR)/common.c $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(CC) $(OPT_COMMON) -std=c11 -DUSE_RESTRICT -ftree-parallelize-loops=4 -fopt-info-loop -fopt-info-vec-missed $(SRC_DIR)/v1_autopar.c $(SRC_DIR)/common.c -o $@ $(LDFLAGS)

$(BUILD_DIR)/v2_openmp: $(SRC_DIR)/v2_openmp.c $(SRC_DIR)/common.c $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(CC) $(OPT_COMMON) -std=c11 -fopenmp $(SRC_DIR)/v2_openmp.c $(SRC_DIR)/common.c -o $@ $(LDFLAGS)

$(BUILD_DIR)/v3_ispc: $(SRC_DIR)/v3_ispc.ispc $(SRC_DIR)/v3_ispc_host.cpp $(SRC_DIR)/common.c $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(ISPC) $(SRC_DIR)/v3_ispc.ispc -o $(BUILD_DIR)/v3_ispc.o -h $(BUILD_DIR)/v3_ispc.h --target=avx2-i32x8
	$(CXX) $(OPT_COMMON) -std=c++17 -pthread -I$(BUILD_DIR) $(SRC_DIR)/v3_ispc_host.cpp $(SRC_DIR)/common.c $(BUILD_DIR)/v3_ispc.o -o $@ $(LDFLAGS)

$(BUILD_DIR)/v4_pthreads: $(SRC_DIR)/v4_pthreads.c $(SRC_DIR)/common.c $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(CC) $(OPT_COMMON) -std=c11 -pthread $(SRC_DIR)/v4_pthreads.c $(SRC_DIR)/common.c -o $@ $(LDFLAGS)

$(BUILD_DIR)/v5_mpi: $(SRC_DIR)/v5_mpi.c $(SRC_DIR)/common.c $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(MPICC) $(OPT_COMMON) -std=c11 $(SRC_DIR)/v5_mpi.c $(SRC_DIR)/common.c -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR) output/* gmon.out
