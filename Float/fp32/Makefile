CXX := /usr/bin/clang++

main: main.cpp
	$(CXX) -o $@ main.cpp

test_memcpy.o: test_memcpy.cpp
	$(CXX) -O2 -c test_memcpy.cpp

obj: test_memcpy.o
