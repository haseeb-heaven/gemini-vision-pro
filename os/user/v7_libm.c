/* ReUnix project code; not part of original Research Unix V7. */
/* Freestanding IEEE-754 double-precision math functions for the IA-32
   True Unix userland library (libm surface needed by upstream GLib/Cairo). */

#include <stddef.h>
#include <stdint.h>
#include <math.h>

typedef union v7_double_bits {
    double value;
    uint64_t bits;
} v7_double_bits;

#define V7_DOUBLE_SIGN 0x8000000000000000ULL
#define V7_DOUBLE_EXP  0x7FF0000000000000ULL
#define V7_DOUBLE_MANT 0x000FFFFFFFFFFFFFULL
#define V7_DOUBLE_IMPLICIT 0x0010000000000000ULL

static double nan_value(void)
{
    v7_double_bits quiet;
    quiet.bits = 0x7FF8000000000000ULL;
    return quiet.value;
}

int64_t v7_double_to_int64(double value)
{
    if (value >= 9.2233720368547758e18)
        return (int64_t)0x7FFFFFFFFFFFFFFFLL;
    if (value <= -9.2233720368547758e18)
        return (int64_t)(-0x7FFFFFFFFFFFFFFFLL - 1);
    return (int64_t)value;
}

double fabs(double value)
{
    v7_double_bits number;
    number.value = value;
    number.bits &= ~V7_DOUBLE_SIGN;
    return number.value;
}

int isnan(double value)
{
    v7_double_bits number;
    number.value = value;
    return (number.bits & ~V7_DOUBLE_SIGN) > V7_DOUBLE_EXP;
}

int isinf(double value)
{
    v7_double_bits number;
    number.value = value;
    return (number.bits & ~V7_DOUBLE_SIGN) == V7_DOUBLE_EXP;
}

int isfinite(double value)
{
    v7_double_bits number;
    number.value = value;
    return (number.bits & ~V7_DOUBLE_SIGN) < V7_DOUBLE_EXP;
}

double floor(double value)
{
    int64_t truncated;
    double result;

    if (isnan(value) || isinf(value) || fabs(value) >= 4503599627370496.0)
        return value;
    truncated = v7_double_to_int64(value);
    result = (double)truncated;
    if (result > value)
        result -= 1.0;
    return result;
}

double ceil(double value)
{
    int64_t truncated;
    double result;

    if (isnan(value) || isinf(value) || fabs(value) >= 4503599627370496.0)
        return value;
    truncated = v7_double_to_int64(value);
    result = (double)truncated;
    if (result < value)
        result += 1.0;
    return result;
}

double trunc(double value)
{
    if (isnan(value) || isinf(value) || fabs(value) >= 4503599627370496.0)
        return value;
    return (double)v7_double_to_int64(value);
}

double round(double value)
{
    if (isnan(value) || isinf(value))
        return value;
    if (value >= 0.0)
        return floor(value + 0.5);
    return ceil(value - 0.5);
}

double nearbyint(double value)
{
    double truncated;
    double frac;

    if (isnan(value) || isinf(value) || fabs(value) >= 4503599627370496.0)
        return value;
    truncated = trunc(value);
    frac = value - truncated;
    if (frac > 0.5)
        return truncated + 1.0;
    if (frac < -0.5)
        return truncated - 1.0;
    if (frac == 0.5 || frac == -0.5) {
        double half = truncated / 2.0;
        if (half != trunc(half))
            return truncated + (frac > 0.0 ? 1.0 : -1.0);
    }
    return truncated;
}

double exp2(double value)
{
    return pow(2.0, value);
}

double rint(double value)
{
    return nearbyint(value);
}

double fmod(double value, double divisor)
{
    double quotient;
    double result;

    if (divisor == 0.0 || isnan(value) || isnan(divisor) || isinf(value))
        return nan_value();
    if (isinf(divisor))
        return value;
    quotient = trunc(value / divisor);
    result = value - quotient * divisor;
    return result;
}

double sqrt(double value)
{
    v7_double_bits estimate;
    double guess;

    if (value <= 0.0) {
        if (value < 0.0)
            return nan_value();
        return value;
    }
    estimate.value = value;
    estimate.bits = ((estimate.bits - V7_DOUBLE_IMPLICIT) >> 1) + V7_DOUBLE_IMPLICIT;
    guess = estimate.value;
    for (int iteration = 0; iteration < 6; iteration++)
        guess = 0.5 * (guess + value / guess);
    return guess;
}

double frexp(double value, int *exponent)
{
    v7_double_bits number;
    int biased;

    if (exponent != NULL)
        *exponent = 0;
    if (value == 0.0 || isnan(value) || isinf(value))
        return value;
    number.value = value;
    biased = (int)((number.bits >> 52) & 0x7FF);
    if (biased == 0) {
        number.bits = (number.bits | (uint64_t)0) & ~V7_DOUBLE_SIGN;
        number.value *= 18014398509481984.0;
        number.value = frexp(number.value, exponent);
        if (exponent != NULL)
            *exponent -= 54;
        number.bits |= value < 0.0 ? V7_DOUBLE_SIGN : 0;
        return number.value;
    }
    if (exponent != NULL)
        *exponent = biased - 1022;
    number.bits = (number.bits & ~V7_DOUBLE_EXP) | ((uint64_t)1022 << 52);
    return number.value;
}

double ldexp(double value, int exponent)
{
    while (exponent > 1023) {
        value *= 8.9884656743115795e307;
        exponent -= 1023;
    }
    while (exponent < -1022) {
        value *= 2.2250738585072014e-308;
        exponent += 1022;
    }
    if (exponent > 0) {
        v7_double_bits scale;
        scale.bits = (uint64_t)(exponent + 1023) << 52;
        return value * scale.value;
    }
    if (exponent < 0) {
        v7_double_bits scale;
        scale.bits = (uint64_t)(exponent + 1023) << 52;
        return value * scale.value;
    }
    return value;
}

long double frexpl(long double value, int *exponent)
{
    return (long double)frexp((double)value, exponent);
}

long double ldexpl(long double value, int exponent)
{
    return (long double)ldexp((double)value, exponent);
}

long double fabsl(long double value)
{
    return (long double)fabs((double)value);
}

long double floorl(long double value)
{
    return (long double)floor((double)value);
}

long double ceill(long double value)
{
    return (long double)ceil((double)value);
}

long double sqrtl(long double value)
{
    return (long double)sqrt((double)value);
}

double exp(double value)
{
    double term = 1.0;
    double sum = 1.0;
    int steps = 60;

    if (value > 709.782712893384)
        return 1.7976931348623157e308;
    if (value < -745.1332191019411)
        return 0.0;
    while (steps-- > 0) {
        term *= value / (double)(60 - steps);
        sum += term;
        if (fabs(term) < 1e-18 * fabs(sum))
            break;
    }
    return sum;
}

double log(double value)
{
    int exponent = 0;
    double mantissa;
    double y;
    double sum;

    if (value <= 0.0)
        return value == 0.0 ? -1.7976931348623157e308 : nan_value();
    mantissa = frexp(value, &exponent);
    if (mantissa < 0.7071067811865476) {
        mantissa *= 2.0;
        exponent--;
    }
    y = (mantissa - 1.0) / (mantissa + 1.0);
    sum = 0.0;
    {
        double power = y;
        double y2 = y * y;
        for (int index = 1; index <= 41; index += 2) {
            sum += power / (double)index;
            power *= y2;
        }
    }
    return 2.0 * sum + (double)exponent * 0.6931471805599453;
}

double log10(double value)
{
    return log(value) / 2.302585092994046;
}

double log2(double value)
{
    return log(value) / 0.6931471805599453;
}

double pow(double base, double exponent)
{
    if (exponent == 0.0)
        return 1.0;
    if (base == 0.0)
        return exponent > 0.0 ? 0.0 : 1.7976931348623157e308;
    if (base < 0.0) {
        double whole = trunc(exponent);
        double magnitude = exp(exponent * log(-base));
        if (fabs(whole - exponent) > 1e-12)
            return nan_value();
        if (fmod(fabs(whole), 2.0) > 0.5)
            magnitude = -magnitude;
        return magnitude;
    }
    return exp(exponent * log(base));
}

static double v7_sin_cos(double value, int cosine)
{
    double reduced = fmod(value, 6.2831853071795864769);
    double result;
    double term;
    double sum;

    if (reduced > 3.14159265358979323846)
        reduced -= 6.2831853071795864769;
    else if (reduced < -3.14159265358979323846)
        reduced += 6.2831853071795864769;
    if (cosine)
        reduced = 1.5707963267948966 - reduced;
    if (reduced > 3.14159265358979323846)
        reduced -= 6.2831853071795864769;
    if (reduced < -3.14159265358979323846)
        reduced += 6.2831853071795864769;
    term = reduced;
    sum = reduced;
    for (int iteration = 1; iteration < 20; iteration++) {
        term *= -(reduced * reduced) / (double)((2 * iteration) * (2 * iteration + 1));
        sum += term;
        if (fabs(term) < 1e-18)
            break;
    }
    result = sum;
    return result;
}

double sin(double value)
{
    return v7_sin_cos(value, 0);
}

double cos(double value)
{
    return v7_sin_cos(value, 1);
}

double tan(double value)
{
    return sin(value) / cos(value);
}

double atan(double value)
{
    double sign = 1.0;
    double x = value;
    double sum;
    double term;
    double x2;
    int terms = 0;

    if (value < 0.0) {
        sign = -1.0;
        x = -value;
    }
    if (x > 1.0)
        x = 1.0 / x;
    x2 = x * x;
    term = x;
    sum = x;
    for (int iteration = 1; iteration < 400; iteration++) {
        term *= -x2;
        sum += term / (double)(2 * iteration + 1);
        terms++;
        if (fabs(term / (double)(2 * iteration + 1)) < 1e-18)
            break;
    }
    if (value > 1.0 || value < -1.0)
        sum = 1.5707963267948966 - sum;
    (void)terms;
    return sign * sum;
}

double atan2(double y, double x)
{
    if (x > 0.0)
        return atan(y / x);
    if (x < 0.0) {
        if (y >= 0.0)
            return atan(y / x) + 3.14159265358979323846;
        return atan(y / x) - 3.14159265358979323846;
    }
    if (y > 0.0)
        return 1.5707963267948966;
    if (y < 0.0)
        return -1.5707963267948966;
    return 0.0;
}

double asin(double value)
{
    if (value >= 1.0)
        return 1.5707963267948966;
    if (value <= -1.0)
        return -1.5707963267948966;
    return atan(value / sqrt(1.0 - value * value));
}

double acos(double value)
{
    return 1.5707963267948966 - asin(value);
}

double sinh(double value)
{
    return 0.5 * (exp(value) - exp(-value));
}

double cosh(double value)
{
    return 0.5 * (exp(value) + exp(-value));
}

double tanh(double value)
{
    double positive = exp(value);
    double negative = exp(-value);
    return (positive - negative) / (positive + negative);
}

double modf(double value, double *integral)
{
    double whole = trunc(value);
    if (integral != NULL)
        *integral = whole;
    return value - whole;
}

float fabsf(float value)
{
    return (float)fabs((double)value);
}

float sqrtf(float value)
{
    return (float)sqrt((double)value);
}

float floorf(float value)
{
    return (float)floor((double)value);
}

float ceilf(float value)
{
    return (float)ceil((double)value);
}

float sinf(float value)
{
    return (float)sin((double)value);
}

float cosf(float value)
{
    return (float)cos((double)value);
}

float powf(float base, float exponent)
{
    return (float)pow((double)base, (double)exponent);
}

float frexpf(float value, int *exponent)
{
    return (float)frexp((double)value, exponent);
}

float ldexpf(float value, int exponent)
{
    return (float)ldexp((double)value, exponent);
}

double hypot(double x, double y)
{
    double ax = fabs(x);
    double ay = fabs(y);
    if (ax < ay) {
        double t = ax;
        ax = ay;
        ay = t;
    }
    if (ax == 0.0)
        return 0.0;
    {
        double r = ay / ax;
        return ax * sqrt(1.0 + r * r);
    }
}

double fmax(double x, double y)
{
    if (isnan(x))
        return y;
    if (isnan(y))
        return x;
    return x > y ? x : y;
}

double fmin(double x, double y)
{
    if (isnan(x))
        return y;
    if (isnan(y))
        return x;
    return x < y ? x : y;
}

double copysign(double x, double y)
{
    v7_double_bits bx;
    v7_double_bits by;
    bx.value = x;
    by.value = y;
    bx.bits = (bx.bits & ~V7_DOUBLE_SIGN) | (by.bits & V7_DOUBLE_SIGN);
    return bx.value;
}

double cbrt(double x)
{
    if (x == 0.0)
        return 0.0;
    {
        double sign = x < 0.0 ? -1.0 : 1.0;
        double ax = fabs(x);
        double g = exp(log(ax) / 3.0);
        g = (2.0 * g + ax / (g * g)) / 3.0;
        g = (2.0 * g + ax / (g * g)) / 3.0;
        return sign * g;
    }
}

long lrint(double x)
{
    return (long)round(x);
}

long lround(double x)
{
    return (long)round(x);
}

long long llrint(double x)
{
    return (long long)round(x);
}

long long llround(double x)
{
    return (long long)round(x);
}

void sincos(double x, double *s, double *c)
{
    if (s != NULL)
        *s = sin(x);
    if (c != NULL)
        *c = cos(x);
}

void sincosf(float x, float *s, float *c)
{
    if (s != NULL)
        *s = (float)sin((double)x);
    if (c != NULL)
        *c = (float)cos((double)x);
}

float tanf(float value)
{
    return (float)tan((double)value);
}

float hypotf(float x, float y)
{
    return (float)hypot((double)x, (double)y);
}

float atanf(float value)
{
    return (float)atan((double)value);
}
