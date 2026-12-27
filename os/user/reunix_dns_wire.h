/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Minimal DNS wire-format encoder/parser shared by the ReUnix C library
 * resolver and the host unit tests. Only A/IN records are consumed; the
 * parser rejects malformed or truncated messages instead of guessing.
 */
#ifndef REUNIX_DNS_WIRE_H
#define REUNIX_DNS_WIRE_H

#define REUNIX_DNS_MAX_MSG 512

static int reunix_dns_build_query(unsigned char *out, int cap,
    unsigned short id, const char *name, unsigned short qtype)
{
	int pos = 12;
	int i;

	if (out == 0 || name == 0 || cap < 12 || *name == '\0')
		return -1;
	for (i = 0; i < 12; i++)
		out[i] = 0;
	out[0] = (unsigned char)(id >> 8);
	out[1] = (unsigned char)(id & 0xff);
	out[2] = 0x01;
	out[5] = 1;
	while (*name != '\0') {
		int len = 0;

		while (name[len] != '\0' && name[len] != '.')
			len++;
		if (len <= 0 || len > 63)
			return -1;
		if (pos + 1 + len + 5 > cap)
			return -1;
		out[pos++] = (unsigned char)len;
		for (i = 0; i < len; i++)
			out[pos++] = (unsigned char)name[i];
		name += len;
		if (*name == '.') {
			name++;
			if (*name == '\0')
				break;
		}
	}
	if (pos + 5 > cap)
		return -1;
	out[pos++] = 0;
	out[pos++] = (unsigned char)(qtype >> 8);
	out[pos++] = (unsigned char)(qtype & 0xff);
	out[pos++] = 0;
	out[pos++] = 1;
	return pos;
}

static int reunix_dns_skip_name(const unsigned char *msg, int len, int pos)
{
	int guard = 0;

	while (pos >= 0 && pos < len) {
		unsigned char c = msg[pos];

		if (c == 0)
			return pos + 1;
		if ((c & 0xc0) == 0xc0) {
			if (pos + 2 > len)
				return -1;
			return pos + 2;
		}
		if ((c & 0xc0) != 0 || c > 63)
			return -1;
		pos += 1 + c;
		if (++guard > 128)
			return -1;
	}
	return -1;
}

/*
 * Parse a DNS response for an A record. Returns 0 and fills addr_out (four
 * bytes, network order) on success; -2 on a non-zero RCODE; -3 on a truncated
 * response; -1 when the message is malformed or has no A answer.
 * Passing expected_id == 0 skips the transaction-ID check.
 */
static int reunix_dns_parse_a(const unsigned char *msg, int len,
    unsigned short expected_id, unsigned char addr_out[4])
{
	unsigned short flags;
	unsigned short id;
	unsigned char rcode;
	int qd;
	int an;
	int i;
	int pos;

	if (msg == 0 || addr_out == 0 || len < 12)
		return -1;
	id = (unsigned short)(((unsigned short)msg[0] << 8) | msg[1]);
	if (expected_id != 0 && id != expected_id)
		return -1;
	flags = (unsigned short)(((unsigned short)msg[2] << 8) | msg[3]);
	if ((flags & 0x8000) == 0)
		return -1;
	if ((flags & 0x0200) != 0)
		return -3;
	rcode = (unsigned char)(flags & 0x0f);
	if (rcode != 0)
		return -2;
	qd = (msg[4] << 8) | msg[5];
	an = (msg[6] << 8) | msg[7];
	pos = 12;
	for (i = 0; i < qd; i++) {
		pos = reunix_dns_skip_name(msg, len, pos);
		if (pos < 0 || pos + 4 > len)
			return -1;
		pos += 4;
	}
	for (i = 0; i < an; i++) {
		unsigned short type;
		unsigned short cls;
		unsigned short rdlen;

		pos = reunix_dns_skip_name(msg, len, pos);
		if (pos < 0 || pos + 10 > len)
			return -1;
		type = (unsigned short)(((unsigned short)msg[pos] << 8) |
		    msg[pos + 1]);
		cls = (unsigned short)(((unsigned short)msg[pos + 2] << 8) |
		    msg[pos + 3]);
		rdlen = (unsigned short)(((unsigned short)msg[pos + 8] << 8) |
		    msg[pos + 9]);
		pos += 10;
		if (pos + rdlen > len)
			return -1;
		if (type == 1 && cls == 1 && rdlen == 4) {
			addr_out[0] = msg[pos];
			addr_out[1] = msg[pos + 1];
			addr_out[2] = msg[pos + 2];
			addr_out[3] = msg[pos + 3];
			return 0;
		}
		pos += rdlen;
	}
	return -1;
}

#endif
