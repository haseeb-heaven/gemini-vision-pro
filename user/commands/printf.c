/* ReUnix project code; not part of original Research Unix V7. */
/* Clean-room C11 implementation of printf(1), V10-compatible escapes. */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FORMAT_CAPACITY 4096
#define FIELD_CAPACITY 2048

static size_t unescape(const char *src, char *dst, size_t capacity)
{
    size_t out = 0;

    while (*src != '\0' && out + 1 < capacity) {
        if (*src != '\\') {
            dst[out++] = *src++;
            continue;
        }
        src++;
        switch (*src) {
        case 'n': dst[out++] = '\n'; src++; break;
        case 't': dst[out++] = '\t'; src++; break;
        case 'r': dst[out++] = '\r'; src++; break;
        case 'b': dst[out++] = '\b'; src++; break;
        case 'f': dst[out++] = '\f'; src++; break;
        case 'v': dst[out++] = '\v'; src++; break;
        case 'a': dst[out++] = '\a'; src++; break;
        case '\\': dst[out++] = '\\'; src++; break;
        case '"': dst[out++] = '"'; src++; break;
        case '0': {
            int value = 0;
            int digits = 0;
            src++;
            while (digits < 3 && *src >= '0' && *src <= '7') {
                value = value * 8 + (*src++ - '0');
                digits++;
            }
            dst[out++] = (char)value;
            break;
        }
        case '\0':
            dst[out++] = '\\';
            break;
        default:
            dst[out++] = *src++;
            break;
        }
    }
    dst[out] = '\0';
    return out;
}

struct spec {
    int left;
    int plus;
    int space;
    int alt;
    int zero;
    int width;
    int precision;
    int have_precision;
};

static void append_char(char *out, size_t cap, size_t *len, char c)
{
    if (*len + 1 < cap) {
        out[(*len)++] = c;
    }
}

static void append_text(char *out, size_t cap, size_t *len, const char *text)
{
    while (*text != '\0') {
        append_char(out, cap, len, *text++);
    }
}

static void append_repeat(char *out, size_t cap, size_t *len, char c, int count)
{
    while (count-- > 0) {
        append_char(out, cap, len, c);
    }
}

static void emit_field(const char *prefix, const char *body, struct spec *sp,
                       char *out, size_t cap, size_t *len)
{
    int total = (int)strlen(prefix) + (int)strlen(body);
    int pad = sp->width > total ? sp->width - total : 0;
    int numeric_zero = sp->zero && !sp->left && !sp->have_precision;

    if (sp->left) {
        append_text(out, cap, len, prefix);
        append_text(out, cap, len, body);
        append_repeat(out, cap, len, ' ', pad);
    } else if (numeric_zero) {
        append_text(out, cap, len, prefix);
        append_repeat(out, cap, len, '0', pad);
        append_text(out, cap, len, body);
    } else {
        append_repeat(out, cap, len, ' ', pad);
        append_text(out, cap, len, prefix);
        append_text(out, cap, len, body);
    }
}

static void u64_to_dec(unsigned long value, char *out, size_t cap)
{
    char tmp[32];
    size_t n = 0;
    size_t pos = 0;

    if (value == 0) {
        tmp[n++] = '0';
    } else {
        while (value > 0UL && n + 1 < sizeof(tmp)) {
            tmp[n++] = (char)('0' + (int)(value % 10UL));
            value /= 10UL;
        }
    }
    while (n > 0 && pos + 1 < cap) {
        out[pos++] = tmp[--n];
    }
    out[pos] = '\0';
}

static void format_fixed(double value, int precision, int alt, char *out, size_t cap)
{
    static const double powers[] = {
        1.0e18, 1.0e17, 1.0e16, 1.0e15, 1.0e14, 1.0e13, 1.0e12, 1.0e11,
        1.0e10, 1.0e9, 1.0e8, 1.0e7, 1.0e6, 1.0e5, 1.0e4, 1.0e3,
        1.0e2, 1.0e1, 1.0
    };
    double frac;
    int i;
    size_t pos = 0;
    int started = 0;

    if (precision < 0) {
        precision = 0;
    }
    if (precision > 30) {
        precision = 30;
    }
    {
        double half = 0.5;
        for (i = 0; i < precision; i++) {
            half /= 10.0;
        }
        value += half;
    }
    if (value < 0.0) {
        value = 0.0;
    }
    if (value > 1.0e19) {
        value = 1.0e19;
    }
    for (i = 0; i < (int)(sizeof(powers) / sizeof(powers[0])); i++) {
        int digit = 0;
        while (value >= powers[i] && digit < 9) {
            value -= powers[i];
            digit++;
        }
        if (digit > 0 || started || i == (int)(sizeof(powers) / sizeof(powers[0])) - 1) {
            started = 1;
            if (pos + 1 < cap) {
                out[pos++] = (char)('0' + digit);
            }
        }
    }
    frac = value;
    if (precision > 0 || alt) {
        if (pos + 1 < cap) {
            out[pos++] = '.';
        }
    }
    for (i = 0; i < precision; i++) {
        int digit;
        frac *= 10.0;
        digit = (int)frac;
        if (digit < 0) {
            digit = 0;
        }
        if (digit > 9) {
            digit = 9;
        }
        frac -= (double)digit;
        if (pos + 1 < cap) {
            out[pos++] = (char)('0' + digit);
        }
    }
    out[pos] = '\0';
}

static void strip_trailing_zeros(char *text)
{
    size_t len = strlen(text);
    size_t end = len;
    const char *exp_pos = strchr(text, 'e');
    if (exp_pos == NULL) {
        exp_pos = strchr(text, 'E');
    }
    if (exp_pos != NULL) {
        end = (size_t)(exp_pos - text);
    }
    while (end > 0 && text[end - 1] == '0') {
        end--;
    }
    if (end > 0 && text[end - 1] == '.') {
        end--;
    }
    if (exp_pos != NULL) {
        size_t suffix = len - (size_t)(exp_pos - text);
        memmove(text + end, exp_pos, suffix + 1);
    } else {
        text[end] = '\0';
    }
}

static void format_exp(double value, int precision, int upper, int alt,
                       char *out, size_t cap)
{
    int exponent = 0;
    char mantissa[128];
    char suffix[16];
    size_t len = 0;
    int i;

    if (precision < 0) {
        precision = 0;
    }
    if (precision > 30) {
        precision = 30;
    }
    if (value > 0.0) {
        while (value >= 10.0) {
            value /= 10.0;
            exponent++;
        }
        while (value < 1.0) {
            value *= 10.0;
            exponent--;
        }
    }
    format_fixed(value, precision, alt, mantissa, sizeof(mantissa));
    if (mantissa[0] == '1' && mantissa[1] == '0') {
        size_t mlen = strlen(mantissa);
        memmove(mantissa + 1, mantissa + 2, mlen - 1);
        exponent++;
    }
    len = (size_t)snprintf(out, cap, "%s%c%c%02d", mantissa,
                           upper ? 'E' : 'e', exponent < 0 ? '-' : '+',
                           exponent < 0 ? -exponent : exponent);
    (void)len;
    (void)suffix;
    (void)i;
}

static void format_float(double value, char conv, struct spec *sp,
                         char *out, size_t cap, size_t *len)
{
    char prefix[4];
    char body[256];
    int plen = 0;
    int precision = sp->have_precision ? sp->precision : 6;
    int upper = (conv == 'E' || conv == 'G' || conv == 'F');
    int is_g = (conv == 'g' || conv == 'G');
    double magnitude = value;

    prefix[0] = '\0';
    if (value < 0.0) {
        prefix[plen++] = '-';
        magnitude = -value;
    } else if (sp->plus) {
        prefix[plen++] = '+';
    } else if (sp->space) {
        prefix[plen++] = ' ';
    }
    prefix[plen] = '\0';

    if (is_g) {
        int p = sp->have_precision ? sp->precision : 6;
        int exponent = 0;
        double probe = magnitude;
        if (p == 0) {
            p = 1;
        }
        if (probe > 0.0) {
            while (probe >= 10.0) {
                probe /= 10.0;
                exponent++;
            }
            while (probe < 1.0) {
                probe *= 10.0;
                exponent--;
            }
        }
        if (exponent < -4 || exponent >= p) {
            format_exp(magnitude, p - 1, upper, sp->alt, body, sizeof(body));
        } else {
            int frac_digits = p - 1 - exponent;
            if (frac_digits < 0) {
                frac_digits = 0;
            }
            format_fixed(magnitude, frac_digits, sp->alt, body, sizeof(body));
        }
        if (!sp->alt) {
            strip_trailing_zeros(body);
        }
    } else if (conv == 'e' || conv == 'E') {
        format_exp(magnitude, precision, upper, sp->alt, body, sizeof(body));
    } else {
        format_fixed(magnitude, precision, sp->alt, body, sizeof(body));
    }
    emit_field(prefix, body, sp, out, cap, len);
}

static unsigned long parse_unsigned_base0(const char *text, int *negative)
{
    unsigned long value = 0;
    int base = 10;
    int sign = 1;

    *negative = 0;
    if (text == NULL) {
        return 0;
    }
    while (*text == ' ' || *text == '\t' || *text == '\n' || *text == '\r') {
        text++;
    }
    if (*text == '-') {
        sign = -1;
        text++;
    } else if (*text == '+') {
        text++;
    }
    if (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        base = 16;
        text += 2;
    } else if (text[0] == '0') {
        base = 8;
    }
    while (*text != '\0') {
        int digit;
        if (*text >= '0' && *text <= '9') {
            digit = *text - '0';
        } else if (*text >= 'a' && *text <= 'f') {
            digit = *text - 'a' + 10;
        } else if (*text >= 'A' && *text <= 'F') {
            digit = *text - 'A' + 10;
        } else {
            break;
        }
        if (digit >= base) {
            break;
        }
        value = value * (unsigned long)base + (unsigned long)digit;
        text++;
    }
    if (sign < 0) {
        *negative = 1;
    }
    return value;
}

static int parse_int_arg(const char *text, int is_signed, long *signed_out,
                         unsigned long *unsigned_out)
{
    int negative = 0;
    unsigned long value;

    if (text == NULL || text[0] == '\0') {
        if (is_signed) {
            *signed_out = 0;
        } else {
            *unsigned_out = 0;
        }
        return 0;
    }
    if (text[0] == '\'' || text[0] == '"') {
        long code = text[1] != '\0' ? (unsigned char)text[1] : 0;
        if (is_signed) {
            *signed_out = code;
        } else {
            *unsigned_out = (unsigned long)code;
        }
        return 0;
    }
    value = parse_unsigned_base0(text, &negative);
    if (is_signed) {
        *signed_out = negative ? -(long)value : (long)value;
    } else {
        *unsigned_out = negative ? (unsigned long)(-(long)value) : value;
    }
    return 0;
}

static double parse_double_arg(const char *text)
{
    double value = 0.0;
    double scale = 0.1;
    int sign = 1;
    int seen_dot = 0;
    int exponent = 0;
    int exponent_sign = 1;

    if (text == NULL) {
        return 0.0;
    }
    while (*text == ' ' || *text == '\t') {
        text++;
    }
    if (*text == '-') {
        sign = -1;
        text++;
    } else if (*text == '+') {
        text++;
    }
    while (*text >= '0' && *text <= '9') {
        value = value * 10.0 + (double)(*text - '0');
        text++;
    }
    if (*text == '.') {
        seen_dot = 1;
        text++;
        while (*text >= '0' && *text <= '9') {
            value += (double)(*text - '0') * scale;
            scale /= 10.0;
            text++;
        }
    }
    (void)seen_dot;
    if (*text == 'e' || *text == 'E') {
        text++;
        if (*text == '-') {
            exponent_sign = -1;
            text++;
        } else if (*text == '+') {
            text++;
        }
        while (*text >= '0' && *text <= '9') {
            exponent = exponent * 10 + (*text - '0');
            text++;
        }
    }
    while (exponent-- > 0) {
        if (exponent_sign > 0) {
            value *= 10.0;
        } else {
            value /= 10.0;
        }
    }
    return sign * value;
}

static const char *next_arg(int argc, char **argv, int *argi)
{
    if (*argi < argc) {
        return argv[(*argi)++];
    }
    return NULL;
}

static void emit_conversion(char conv, struct spec *sp, const char *value,
                            char *out, size_t cap, size_t *len)
{
    char prefix[4];
    char body[FIELD_CAPACITY];
    size_t blen = 0;

    prefix[0] = '\0';
    body[0] = '\0';

    switch (conv) {
    case 's': {
        size_t slen = value != NULL ? strlen(value) : 0;
        if (sp->have_precision && (size_t)sp->precision < slen) {
            slen = (size_t)sp->precision;
        }
        if (slen >= sizeof(body)) {
            slen = sizeof(body) - 1;
        }
        if (slen > 0) {
            memcpy(body, value, slen);
        }
        body[slen] = '\0';
        emit_field(prefix, body, sp, out, cap, len);
        return;
    }
    case 'c': {
        body[0] = value != NULL && value[0] != '\0' ? value[0] : '\0';
        body[1] = '\0';
        if (body[0] == '\0') {
            int pad = sp->width > 1 ? sp->width - 1 : 0;
            if (!sp->left) {
                append_repeat(out, cap, len, ' ', pad);
            }
            append_char(out, cap, len, '\0');
            if (sp->left) {
                append_repeat(out, cap, len, ' ', pad);
            }
            return;
        }
        emit_field(prefix, body, sp, out, cap, len);
        return;
    }
    case 'd':
    case 'i': {
        long sv = 0;
        unsigned long mag;
        char digits[64];
        int i;
        parse_int_arg(value, 1, &sv, NULL);
        if (sv < 0) {
            prefix[0] = '-';
            prefix[1] = '\0';
            mag = (unsigned long)(-(sv + 1)) + 1UL;
        } else {
            mag = (unsigned long)sv;
            if (sp->plus) {
                prefix[0] = '+';
                prefix[1] = '\0';
            } else if (sp->space) {
                prefix[0] = ' ';
                prefix[1] = '\0';
            }
        }
        u64_to_dec(mag, digits, sizeof(digits));
        if (sp->have_precision && sp->precision == 0 && mag == 0) {
            digits[0] = '\0';
        }
        blen = strlen(digits);
        if (sp->have_precision && sp->precision > (int)blen) {
            int pad = sp->precision - (int)blen;
            for (i = 0; i < pad && blen + 1 < sizeof(body); i++) {
                body[i] = '0';
            }
            memcpy(body + i, digits, blen + 1);
        } else {
            memcpy(body, digits, blen + 1);
        }
        emit_field(prefix, body, sp, out, cap, len);
        return;
    }
    case 'u':
    case 'o':
    case 'x':
    case 'X': {
        unsigned long uv = 0;
        char digits[64];
        parse_int_arg(value, 0, NULL, &uv);
        if (conv == 'u') {
            u64_to_dec(uv, digits, sizeof(digits));
        } else {
            const char *hex = conv == 'X' ? "0123456789ABCDEF" : "0123456789abcdef";
            unsigned base = (conv == 'o') ? 8U : 16U;
            char tmp[64];
            size_t n = 0;
            size_t k = 0;
            if (uv == 0) {
                tmp[n++] = '0';
            } else {
                while (uv > 0 && n + 1 < sizeof(tmp)) {
                    tmp[n++] = hex[uv % base];
                    uv /= base;
                }
            }
            while (n > 0 && k + 1 < sizeof(digits)) {
                digits[k++] = tmp[--n];
            }
            digits[k] = '\0';
        }
        blen = strlen(digits);
        if (sp->have_precision && sp->precision == 0 && digits[0] == '0' && blen == 1) {
            digits[0] = '\0';
            blen = 0;
        }
        if (sp->have_precision && sp->precision > (int)blen) {
            int pad = sp->precision - (int)blen;
            int i;
            for (i = 0; i < pad && (size_t)i + 1 < sizeof(body); i++) {
                body[i] = '0';
            }
            if ((size_t)i + blen < sizeof(body)) {
                memcpy(body + i, digits, blen + 1);
            }
        } else {
            memcpy(body, digits, blen + 1);
        }
        if (sp->alt) {
            if (conv == 'o') {
                if (body[0] != '0') {
                    memmove(body + 1, body, strlen(body) + 1);
                    body[0] = '0';
                }
            } else if (conv == 'x' || conv == 'X') {
                if (body[0] != '0' || body[1] != '\0') {
                    prefix[0] = '0';
                    prefix[1] = conv;
                    prefix[2] = '\0';
                }
            }
        }
        emit_field(prefix, body, sp, out, cap, len);
        return;
    }
    case 'e':
    case 'E':
    case 'f':
    case 'F':
    case 'g':
    case 'G': {
        double dv = parse_double_arg(value);
        format_float(dv, conv, sp, out, cap, len);
        return;
    }
    default:
        append_char(out, cap, len, '%');
        append_char(out, cap, len, conv);
        return;
    }
}

int main(int argc, char **argv)
{
    char format[FORMAT_CAPACITY];
    size_t format_len;
    int argi = 2;

    if (argc < 2) {
        return 1;
    }
    format_len = unescape(argv[1], format, sizeof(format));

    do {
        const char *end = format + format_len;
        const char *cursor = format;
        int used_arg = 0;

        while (cursor < end) {
            if (*cursor != '%') {
                putchar((unsigned char)*cursor++);
                continue;
            }
            cursor++;
            if (cursor < end && *cursor == '%') {
                putchar('%');
                cursor++;
                continue;
            }
            {
                struct spec sp;
                char conv;
                const char *value;

                memset(&sp, 0, sizeof(sp));
                sp.precision = 0;
                while (cursor < end) {
                    char c = *cursor;
                    if (c == '-') {
                        sp.left = 1;
                    } else if (c == '+') {
                        sp.plus = 1;
                    } else if (c == ' ') {
                        sp.space = 1;
                    } else if (c == '#') {
                        sp.alt = 1;
                    } else if (c == '0') {
                        sp.zero = 1;
                    } else if (c == '\'') {
                        /* thousands grouping ignored */
                    } else {
                        break;
                    }
                    cursor++;
                }
                if (cursor < end && *cursor == '*') {
                    const char *w = next_arg(argc, argv, &argi);
                    used_arg = 1;
                    sp.width = w != NULL ? (int)atoi(w) : 0;
                    cursor++;
                } else {
                    while (cursor < end && *cursor >= '0' && *cursor <= '9') {
                        sp.width = sp.width * 10 + (*cursor++ - '0');
                    }
                }
                if (cursor < end && *cursor == '.') {
                    cursor++;
                    sp.have_precision = 1;
                    sp.precision = 0;
                    if (cursor < end && *cursor == '*') {
                        const char *p = next_arg(argc, argv, &argi);
                        used_arg = 1;
                        sp.precision = p != NULL ? (int)atoi(p) : 0;
                        cursor++;
                    } else {
                        while (cursor < end && *cursor >= '0' && *cursor <= '9') {
                            sp.precision = sp.precision * 10 + (*cursor++ - '0');
                        }
                    }
                }
                while (cursor < end && (*cursor == 'l' || *cursor == 'h' ||
                       *cursor == 'L' || *cursor == 'z' || *cursor == 'j' ||
                       *cursor == 't')) {
                    cursor++;
                }
                if (cursor >= end) {
                    break;
                }
                conv = *cursor++;
                value = NULL;
                if (conv == '%') {
                    putchar('%');
                    continue;
                }
                used_arg = 1;
                value = next_arg(argc, argv, &argi);
                {
                    size_t out_len = 0;
                    char out[FIELD_CAPACITY];
                    emit_conversion(conv, &sp, value, out, sizeof(out), &out_len);
                    if (out_len > 0) {
                        fwrite(out, 1, out_len, stdout);
                    }
                }
            }
        }
        if (!used_arg || argi >= argc) {
            break;
        }
    } while (1);
    return 0;
}
