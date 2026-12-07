#pragma once
#include <cmath>
#include <cstdio>
#include <exception>

namespace tu {
inline int& passed() { static int n = 0; return n; }
inline int& failed() { static int n = 0; return n; }
}

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) { ++tu::passed(); }                                        \
        else { ++tu::failed();                                               \
               std::printf("  [ECHEC] %s:%d  %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

#define CHECK_NEAR(a, b, tol) CHECK(std::fabs((double)(a) - (double)(b)) <= (tol))

#define CHECK_THROWS(expr)                                                   \
    do {                                                                     \
        bool threw = false;                                                  \
        try { (void)(expr); } catch (const std::exception&) { threw = true; } \
        CHECK(threw);                                                        \
    } while (0)

#define RUN_TEST(fn)                                                         \
    do { std::printf("[ RUN ] %s\n", #fn); fn(); } while (0)

#define TEST_SUMMARY()                                                       \
    (std::printf("\n=== %d OK, %d echec(s) ===\n", tu::passed(), tu::failed()), \
     tu::failed() == 0 ? 0 : 1)