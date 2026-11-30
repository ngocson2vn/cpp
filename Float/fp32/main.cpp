#include <iostream>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>

// Copy exactly 32 bits
uint32_t convert_to_u32(float x) {
  uint32_t ret = 0;
  std::memcpy(&ret, &x, sizeof(ret));
  return ret;
}

// NOTE: std::ldexp(x, n) = x * 2^n
void decode_float(float x) {
  uint32_t x_in_u32 = convert_to_u32(x);

  auto S = x_in_u32 >> 31;

  // 0xFF = 1111|1111 (8 bits are set)
  auto E = (x_in_u32 >> 23) & 0xFF;

  // 0x7FFFFF = 0111|1111|1111|1111|1111|1111 (23 bits are set)
  auto F = x_in_u32 & 0x7FFFFF;
  std::cout << "S: " << S << std::endl;
  std::cout << "E: " << E << std::endl;
  std::cout << "F: " << F << std::endl << std::endl;

  std::cout << "Derived float from S, F, and E:" << std::endl;

  double sign = (S == 0 ? 1 : -1);

  // Special cases
  if (E == 0) {
    std::cout << sign * std::ldexp(F * 1.0 / 0x800000, -126) << std::endl;
  } 

  // E == 255
  // (1) If F == 0, then the value is Inf or -Inf depending on the sign bit
  // (2) If F != 0, then the value is NaN
  else if (E == 255) {
    if (F == 0) {
      std::cout << (sign < 0 ? "-Inf": "Inf") << std::endl;
    } else {
      std::cout << "NaN" << std::endl;
    }
  } 
  
  // E != 0 and E != 255
  // NOTE: 0x800000 == 2^23
  else {
    std::cout << sign * std::ldexp(1.0 + F * 1.0 / 0x800000, int32_t(E) - 127) << std::endl;
  }
}


void convert_fp32_fp16(float x) {
  std::cout << "Convert a float32 to float16:" << std::endl;

  uint32_t x_in_u32 = convert_to_u32(x);

  auto S = x_in_u32 >> 31;

  // 0xFF = 1111|1111 (8 bits are set)
  auto E = (x_in_u32 >> 23) & 0xFF;

  // 0x7FFFFF = 0111|1111|1111|1111|1111|1111 (23 bits are set)
  auto F = x_in_u32 & 0x7FFFFF;
}

int main(int argc, char** argv) {
  // x in bits: 
  //   S   | EEEEEEEE | FFFFFFFFFFFFFFFFFFFFFFF
  // 1 bit |  8 bits  |        23 bits         
  // x = (-1)^S * 1.F * 2^(E - bias), where bias = 127
  // S is 1 sign bit, which is either 0 or 1.
  // 1.F = 1.0 + N / 2^23, where N is the corresponding integer represented by 23 F bits
  // E is the corresponding integer represented by 8 E bits
  // 
  // auto bits = std::bitset<32>(x_in_u32);
  // auto bits_str = bits.to_string();
  // std::cout << "3.140625: " << bits_str << std::endl;
  // std::cout << "S: " << std::bitset<1>(S) << std::endl;
  // std::cout << "E: " << std::bitset<8>(E) << std::endl;
  // std::cout << "F: " << std::bitset<23>(F) << std::endl << std::endl;

  float x = 3.140625;
  std::cout << std::fixed << std::setprecision(6);

  decode_float(x);

  std::cout << std::endl;

  convert_fp32_fp16(x);

  return 0;
}
