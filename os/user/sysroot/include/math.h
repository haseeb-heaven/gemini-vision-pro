/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_MATH_H
#define _TRUEUNIX_MATH_H

#ifdef __cplusplus
extern "C" {
#endif

double floor(double x);
double fmod(double x, double y);
double atan2(double y, double x);
#define G_PI 3.14159265358979323846
double ceil(double x);
double fabs(double x);
double sqrt(double x);
double hypot(double x, double y);
float hypotf(float x, float y);
void sincos(double x, double *s, double *c);
void sincosf(float x, float *s, float *c);
long lrint(double x);
long lround(double x);
long long llrint(double x);
long long llround(double x);
double fmax(double x, double y);
double fmin(double x, double y);
double copysign(double x, double y);
double cbrt(double x);
double pow(double x, double y);
double sin(double x);
double cos(double x);
#define M_PI 3.14159265358979323846
#define M_SQRT2 1.41421356237309504880
#define M_SQRT1_2 0.70710678118654752440
#define M_LN2 0.69314718055994530942
#define M_LN10 2.30258509299404568402
#define M_PI_2 1.57079632679489661923
#define M_PI_4 0.78539816339744830962


#ifndef __cplusplus
int isnan(double value);
int isinf(double value);
int isfinite(double value);
#else
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)
#define isfinite(x) __builtin_isfinite(x)
#endif
double trunc(double value);
double round(double value);
double nearbyint(double value);
double rint(double value);
double exp2(double value);
double frexp(double value, int *exponent);
double ldexp(double value, int exponent);
long double frexpl(long double value, int *exponent);
long double ldexpl(long double value, int exponent);
long double fabsl(long double value);
long double floorl(long double value);
long double ceill(long double value);
long double sqrtl(long double value);
double exp(double value);
double log(double value);
double log10(double value);
double log2(double value);
double tan(double value);
float tanf(float value);
double asin(double value);
double acos(double value);
double atan(double value);
float atanf(float value);
double sinh(double value);
double cosh(double value);
double tanh(double value);
double modf(double value, double *integral);
float fabsf(float value);
float sqrtf(float value);
float floorf(float value);
float ceilf(float value);
float sinf(float value);
float cosf(float value);
float powf(float base, float exponent);
float frexpf(float value, int *exponent);
float ldexpf(float value, int exponent);
#define FP_NAN 0
#define FP_INFINITE 1
#define FP_ZERO 2
#define FP_SUBNORMAL 3
#define FP_NORMAL 4
#define HUGE_VAL 1.7976931348623157e308
#define INFINITY 1.7976931348623157e308
#define NAN 0.0


#ifdef __cplusplus
}
#endif
#endif
