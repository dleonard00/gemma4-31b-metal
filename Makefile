CXX      = clang++
OBJCXX   = clang++
METAL    = xcrun -sdk macosx metal
METALLIB = xcrun -sdk macosx metallib

CXXFLAGS    = -O3 -std=c++20 -arch arm64 -I native -I src -I include
OBJCXXFLAGS = -O3 -std=c++20 -fobjc-arc -arch arm64 -I native
METALFLAGS  = -std=metal4.1 -O3 -ffast-math -I metal
LDFLAGS     = -lpthread -framework Metal -framework Foundation -framework Accelerate

all: dylib test http
dylib: build/libgemma4_metal.dylib
test: build/gemma4-test
http: build/gemma4-http
metallib: build/gemma4.metallib

build:
	mkdir -p build

build/kernels_gemma4.air: metal/kernels_gemma4.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_gemma4.metal -o $@

build/gemma4.metallib: build/kernels_gemma4.air
	$(METALLIB) $< -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/metal_bridge.mm -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/libgemma4_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared $^ $(LDFLAGS) -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/gemma4-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build/http_server.o: src/http_server.cpp src/engine.hpp src/spm_detok.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h include/mm_sidecar_client.hpp | build
	$(CXX) $(CXXFLAGS) -c src/http_server.cpp -o $@

build/gemma4-http: build/http_server.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build
