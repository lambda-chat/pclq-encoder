CXXFLAGS = -O3 -std=c++17 -fPIC -shared
all: scl.so libpclq_rt_cpu.so oracle.so
scl.so: scl.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
libpclq_rt_cpu.so: vendor/kumiko/csrc/pclq_rt_transcode_cpu.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
oracle.so: oracle.cpp vendor/kumiko/csrc/pclq_rt_transcode_cpu.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
