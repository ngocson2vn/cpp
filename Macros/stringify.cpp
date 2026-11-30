#include <iostream>

#define UINT32_C(c)	c ## U

int main(int argc, char** argv) {
  auto c = UINT32_C(0x77800000);
  std::cout << "c: " << c << std::endl;

  return 0;
}
