CC = clang
.PHONY: all production web pal
CXX = clang++
CFLAGS = -std=c11 -O3 -Wall -Wextra
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -ffp-contract=off

all: build/stage.so build/prism.so build/score.so

production: all build/prism_gl.so build/haar_pixels.so

build/haar_pixels.so: ../haar_pixels.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@

web: production build/prism.wasm

# The unmodified, zlib-licensed cycle engines keep their original notices.
CHIPS_REF = 7ef8776f637a6424ac615da64de6b968b06de791
CHIPS_DIR ?= $(JOB)/vendor/chips-$(CHIPS_REF)
$(CHIPS_DIR)/%.h:
	mkdir -p $(CHIPS_DIR)
	curl -fsSL https://raw.githubusercontent.com/floooh/chips/$(CHIPS_REF)/chips/$*.h -o $@.tmp
	mv $@.tmp $@

pal: build/pal.so build/haar_pixels.so
build/pal.so: pal.c $(addprefix $(CHIPS_DIR)/,chips_common.h m6502.h m6569.h m6581.h)
	mkdir -p build
	$(CC) $(CFLAGS) -I$(CHIPS_DIR) -ffp-contract=off -fPIC -shared $< -o $@

build/prism.wasm: prism_synth.cpp Makefile
	mkdir -p build
	zig c++ -target wasm32-wasi -mexec-model=reactor -std=c++17 -O3 -fno-exceptions -ffp-contract=off -Wl,--export=prism_create -Wl,--export=prism_copy -Wl,--export=prism_render -Wl,--export=prism_destroy -Wl,--export=malloc -Wl,--export=free -Wl,--strip-all prism_synth.cpp -o $@

build/stage.so: stage.c interpreter.c
	mkdir -p build
	$(CC) $(CFLAGS) -fPIC -shared stage.c -o $@

build/score.so: score.c stage.c interpreter.c
	mkdir -p build
	$(CC) $(CFLAGS) -fPIC -shared -DSCORE_NATIVE score.c -o $@

build/prism.so: prism_synth.cpp Makefile
	mkdir -p build
	$(CXX) $(CXXFLAGS) -fPIC -shared prism_synth.cpp -o $@

build/prism_gl.so: prism_gl.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -fPIC -shared prism_gl.cpp -framework OpenGL -o $@
