# Extension headers come from the selected MLX and nanobind packages.
BUILD ?= $(JOB)/vendor
NB = $(BUILD)/nanobind
MLX = $(BUILD)/mlx
PYINC = $(shell $(PY) -m sysconfig | awk '/^[[:space:]]*include =/ {gsub(/"/,"",$$3);print $$3}')
FLAGS = -std=c++20 -O3 -DNDEBUG -fvisibility=hidden -I$(PYINC) -I$(NB)/include -I$(NB)/ext/robin_map/include -I$(MLX)/include
all: $(BUILD)/_tensor_group.so
$(BUILD)/nanobind.o: $(NB)/src/nb_combined.cpp
	clang++ $(FLAGS) -c $< -o $@
$(BUILD)/_tensor_group.so: tensor_group.cpp tensor_group.h tensor_mesh.h tensor_cycle.h $(BUILD)/nanobind.o
	clang++ $(FLAGS) -DNB_DOMAIN=mlx $(filter-out %.h,$^) -bundle -undefined dynamic_lookup -L$(MLX)/lib -lmlx -Wl,-rpath,$(MLX)/lib -framework Accelerate -o $@.tmp
	mv $@.tmp $@
