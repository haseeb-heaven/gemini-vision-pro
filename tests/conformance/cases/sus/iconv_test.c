/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <iconv.h>

static int convert(const char *tocode, const char *fromcode,
                   const char *input, size_t input_len,
                   char *output, size_t output_cap, size_t *output_len)
{
    iconv_t cd = iconv_open(tocode, fromcode);
    char *in = (char *)input;
    char *out = output;
    size_t inleft = input_len;
    size_t outleft = output_cap;
    size_t r;

    if (cd == (iconv_t)-1)
        return -1;
    r = iconv(cd, &in, &inleft, &out, &outleft);
    iconv_close(cd);
    if (r == (size_t)-1)
        return -2;
    *output_len = (size_t)(out - output);
    return inleft == 0 ? 0 : -2;
}

int main(void)
{
    iconv_t cd;
    char out[32];
    size_t outlen = 0;
    int r;

    r = convert("ISO-8859-1", "UTF-8", "caf\xC3\xA9", 5, out, sizeof(out), &outlen);
    CONF_CHECK(r == 0 && outlen == 4 && (unsigned char)out[3] == 0xE9,
               "UTF-8 to Latin-1");

    r = convert("UTF-8", "Latin-1", "caf\xE9", 4, out, sizeof(out), &outlen);
    CONF_CHECK(r == 0 && outlen == 5 && (unsigned char)out[3] == 0xC3 &&
               (unsigned char)out[4] == 0xA9, "Latin-1 to UTF-8");

    r = convert("US-ASCII", "UTF-8", "ok", 2, out, sizeof(out), &outlen);
    CONF_CHECK(r == 0 && outlen == 2 && out[0] == 'o' && out[1] == 'k',
               "UTF-8 to ASCII");

    r = convert("UTF-16LE", "UTF-8", "A\xC3\xA9", 3, out, sizeof(out), &outlen);
    CONF_CHECK(r == 0 && outlen == 4 && out[0] == 'A' && out[1] == 0 &&
               (unsigned char)out[2] == 0xE9 && out[3] == 0,
               "UTF-8 to UTF-16LE");

    r = convert("UTF-8", "UTF-16LE", "A\x00\xE9\x00", 4, out, sizeof(out), &outlen);
    CONF_CHECK(r == 0 && outlen == 3 && out[0] == 'A' &&
               (unsigned char)out[1] == 0xC3 && (unsigned char)out[2] == 0xA9,
               "UTF-16LE to UTF-8");

    cd = iconv_open("ASCII", "UTF-8");
    CONF_CHECK(cd != (iconv_t)-1, "iconv_open ASCII/UTF-8");
    {
        char bad[] = "\xC3\xA9";
        char *in = bad;
        char *outp = out;
        size_t inleft = 2;
        size_t outleft = sizeof(out);
        size_t res;

        errno = 0;
        res = iconv(cd, &in, &inleft, &outp, &outleft);
        CONF_CHECK(res == (size_t)-1 && errno == EILSEQ,
                   "non-ASCII to ASCII reports EILSEQ");
    }
    CONF_CHECK(iconv_close(cd) == 0, "iconv_close");

    errno = 0;
    CONF_CHECK(iconv_open("NO-SUCH-ENCODING", "UTF-8") == (iconv_t)-1 &&
               errno == EINVAL, "unknown encoding returns EINVAL");
    return conf_finish();
}
