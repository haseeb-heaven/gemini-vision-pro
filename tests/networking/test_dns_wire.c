/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Host unit tests for the shared DNS wire encoder/parser used by the ReUnix
 * C library resolver.
 */
#include <stdio.h>
#include <string.h>
#include "../../os/user/reunix_dns_wire.h"

static int failures;
static int checks;

#define CHECK(cond, msg) do { \
	checks++; \
	if (!(cond)) { \
		printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
		failures++; \
	} \
} while (0)

static void put16(unsigned char *p, unsigned short v)
{
	p[0] = (unsigned char)(v >> 8);
	p[1] = (unsigned char)(v & 0xff);
}

static int begin_reply(unsigned char *msg, unsigned short id,
    unsigned short flags, const char *name, unsigned short ancount)
{
	int pos = 12;
	const char *p = name;

	memset(msg, 0, 128);
	put16(msg, id);
	put16(msg + 2, flags);
	put16(msg + 4, 1);
	put16(msg + 6, ancount);
	while (*p != '\0') {
		int len = 0;

		while (p[len] != '\0' && p[len] != '.')
			len++;
		msg[pos++] = (unsigned char)len;
		memcpy(msg + pos, p, (size_t)len);
		pos += len;
		p += len;
		if (*p == '.')
			p++;
	}
	msg[pos++] = 0;
	put16(msg + pos, 1);
	pos += 2;
	put16(msg + pos, 1);
	pos += 2;
	return pos;
}

static int add_answer_a(unsigned char *msg, int pos, int compressed,
    unsigned char a, unsigned char b, unsigned char c, unsigned char d)
{
	if (compressed) {
		msg[pos++] = 0xc0;
		msg[pos++] = 0x0c;
	} else {
		int nlen = 0;

		while (msg[12 + nlen] != 0)
			nlen += 1 + msg[12 + nlen];
		nlen++;
		memcpy(msg + pos, msg + 12, (size_t)nlen);
		pos += nlen;
	}
	put16(msg + pos, 1);
	put16(msg + pos + 2, 1);
	put16(msg + pos + 4, 60);
	put16(msg + pos + 8, 4);
	pos += 10;
	msg[pos++] = a;
	msg[pos++] = b;
	msg[pos++] = c;
	msg[pos++] = d;
	return pos;
}

static void test_query_encoding(void)
{
	unsigned char q[512];
	int n;

	n = reunix_dns_build_query(q, (int)sizeof(q), 0x1234, "example.com", 1);
	CHECK(n == 29, "query length");
	CHECK(q[0] == 0x12 && q[1] == 0x34, "query id");
	CHECK(q[2] == 0x01 && q[3] == 0x00, "recursion desired");
	CHECK(q[4] == 0 && q[5] == 1, "qdcount one");
	CHECK(q[12] == 7 && memcmp(q + 13, "example", 7) == 0, "first label");
	CHECK(q[20] == 3 && memcmp(q + 21, "com", 3) == 0, "second label");
	CHECK(q[24] == 0, "root label");
	CHECK(q[25] == 0 && q[26] == 1, "qtype A");
	CHECK(q[27] == 0 && q[28] == 1, "qclass IN");
	CHECK(reunix_dns_build_query(q, (int)sizeof(q), 1, "", 1) < 0,
	    "empty name rejected");
	CHECK(reunix_dns_build_query(q, (int)sizeof(q), 1, "a..b", 1) < 0,
	    "empty label rejected");
	CHECK(reunix_dns_build_query(q, 8, 1, "example.com", 1) < 0,
	    "small buffer rejected");
}

static void test_parse_a(void)
{
	unsigned char msg[128];
	unsigned char addr[4];
	int pos;
	int r;

	pos = begin_reply(msg, 0x2222, 0x8180, "example.com", 1);
	pos = add_answer_a(msg, pos, 1, 93, 184, 216, 34);
	r = reunix_dns_parse_a(msg, pos, 0x2222, addr);
	CHECK(r == 0, "A response parses");
	CHECK(addr[0] == 93 && addr[1] == 184 && addr[2] == 216 && addr[3] == 34,
	    "A address bytes");
	r = reunix_dns_parse_a(msg, pos, 0x3333, addr);
	CHECK(r == -1, "wrong transaction id rejected");
	r = reunix_dns_parse_a(msg, pos, 0, addr);
	CHECK(r == 0, "zero id skips transaction check");

	pos = begin_reply(msg, 0x2222, 0x8180, "example.com", 1);
	pos = add_answer_a(msg, pos, 0, 10, 0, 2, 1);
	r = reunix_dns_parse_a(msg, pos, 0x2222, addr);
	CHECK(r == 0 && addr[0] == 10 && addr[3] == 1,
	    "uncompressed answer name parses");
}

static void test_parse_errors(void)
{
	unsigned char msg[128];
	unsigned char addr[4];
	int pos;
	int r;

	pos = begin_reply(msg, 0x4444, 0x8183, "missing.test", 0);
	r = reunix_dns_parse_a(msg, pos, 0x4444, addr);
	CHECK(r == -2, "NXDOMAIN status");

	pos = begin_reply(msg, 0x4444, 0x8380, "example.com", 1);
	pos = add_answer_a(msg, pos, 1, 1, 2, 3, 4);
	r = reunix_dns_parse_a(msg, pos, 0x4444, addr);
	CHECK(r == -3, "truncated flag rejected");

	pos = begin_reply(msg, 0x4444, 0x8180, "example.com", 1);
	pos = add_answer_a(msg, pos, 1, 1, 2, 3, 4);
	r = reunix_dns_parse_a(msg, pos - 1, 0x4444, addr);
	CHECK(r == -1, "short message rejected");

	pos = begin_reply(msg, 0x4444, 0x8180, "example.com", 1);
	msg[pos++] = 0xc0;
	msg[pos++] = 0x0c;
	put16(msg + pos, 1);
	put16(msg + pos + 2, 1);
	put16(msg + pos + 4, 60);
	put16(msg + pos + 8, 3);
	pos += 10;
	msg[pos++] = 1;
	msg[pos++] = 2;
	msg[pos++] = 3;
	r = reunix_dns_parse_a(msg, pos, 0x4444, addr);
	CHECK(r == -1, "short A rdata rejected");

	msg[2] = 0x01;
	msg[3] = 0x80;
	r = reunix_dns_parse_a(msg, pos, 0x4444, addr);
	CHECK(r == -1, "query treated as response rejected");
}

static void test_parse_cname_chain(void)
{
	unsigned char msg[160];
	unsigned char addr[4];
	int pos;
	int r;

	pos = begin_reply(msg, 0x5555, 0x8180, "alias.test", 2);
	msg[pos++] = 0xc0;
	msg[pos++] = 0x0c;
	put16(msg + pos, 5);
	put16(msg + pos + 2, 1);
	put16(msg + pos + 4, 60);
	put16(msg + pos + 8, 7);
	pos += 10;
	msg[pos++] = 5;
	memcpy(msg + pos, "alias", 5);
	pos += 5;
	msg[pos++] = 0;
	pos = add_answer_a(msg, pos, 1, 192, 0, 2, 55);
	r = reunix_dns_parse_a(msg, pos, 0x5555, addr);
	CHECK(r == 0 && addr[0] == 192 && addr[3] == 55,
	    "CNAME chain followed to A record");
}

int main(void)
{
	test_query_encoding();
	test_parse_a();
	test_parse_errors();
	test_parse_cname_chain();
	if (failures != 0) {
		printf("%d/%d DNS checks failed\n", failures, checks);
		return 1;
	}
	printf("reunix-dns-wire-test: %d checks passed\n", checks);
	return 0;
}
