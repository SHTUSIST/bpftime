// SPDX-License-Identifier: MIT
#include <stdint.h>

static volatile uint64_t sink = 0;

__attribute__((noinline)) static uint64_t c_hot_leaf(uint64_t x)
{
	for (int i = 0; i < 64; ++i) {
		x = x * 6364136223846793005ULL + 1442695040888963407ULL;
	}
	return x;
}

__attribute__((noinline)) static uint64_t c_mid_compute(uint64_t x)
{
	return c_hot_leaf(x ^ 0x9e3779b97f4a7c15ULL);
}

__attribute__((noinline)) static uint64_t c_outer_dispatch(uint64_t x)
{
	return c_mid_compute(x + 1ULL);
}

int main(void)
{
	uint64_t acc = 1;
	for (;;) {
		acc = c_outer_dispatch(acc);
		sink = acc;
	}
}
