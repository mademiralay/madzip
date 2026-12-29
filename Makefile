CXX ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -fPIC

all: madzip/libmadzip.so

madzip/libmadzip.so: csrc/madzip_capi.cpp csrc/madzip_core.hpp
	$(CXX) $(CXXFLAGS) -shared csrc/madzip_capi.cpp -o madzip/libmadzip.so

clean:
	rm -f madzip/libmadzip.so
