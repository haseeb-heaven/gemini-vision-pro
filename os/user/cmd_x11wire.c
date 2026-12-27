/* ReUnix project code; not part of original Research Unix V7.
 * Independent X11 wire-protocol probe. Speaks the X11 protocol directly over
 * an AF_UNIX socket without libX11, verifying that /usr/bin/Xorg accepts a
 * standard X11 connection setup and core/extension requests byte-for-byte. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <poll.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>

#define WIRE_SOCK_PATH "/usr/reunix-x11.sock"

static int fd = -1;
static int failures = 0;

static uint16_t g16(const uint8_t *p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
static uint32_t g32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void p16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void p32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static uint32_t pad4(uint32_t n) { return (n + 3U) & ~3U; }

static int read_exact(void *buf, uint32_t len)
{
    uint8_t *p = (uint8_t *)buf;
    uint32_t off = 0;
    while (off < len) {
        struct pollfd pfd;
        ssize_t n;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        if (poll(&pfd, 1, 4000) <= 0)
            return -1;
        n = recv(fd, p + off, len - off, 0);
        if (n <= 0)
            return -1;
        off += (uint32_t)n;
    }
    return 0;
}

static int send_req(const uint8_t *req, uint32_t total)
{
    uint32_t off = 0;
    while (off < total) {
        ssize_t n = send(fd, req + off, total - off, 0);
        if (n <= 0)
            return -1;
        off += (uint32_t)n;
    }
    return 0;
}

static int discard_bytes(uint32_t len)
{
    uint8_t discard[64];
    while (len > 0U) {
        uint32_t chunk = len < sizeof(discard) ? len : (uint32_t)sizeof(discard);
        if (read_exact(discard, chunk) < 0)
            return -1;
        len -= chunk;
    }
    return 0;
}

static int read_packet(uint8_t pkt[32], uint8_t *extra, uint32_t extra_cap,
                       uint32_t *extra_len)
{
    for (;;) {
        uint32_t len;
        if (read_exact(pkt, 32) < 0)
            return -1;
        if (pkt[0] == 0)
            return -2;
        if (pkt[0] != 1)
            continue;
        len = g32(pkt + 4) * 4U;
        if (len == 0U) {
            if (extra_len) *extra_len = 0;
            return 0;
        }
        if (extra != NULL && len <= extra_cap) {
            if (read_exact(extra, len) < 0)
                return -1;
            if (extra_len) *extra_len = len;
            return 0;
        }
        if (discard_bytes(len) < 0)
            return -1;
        if (extra_len) *extra_len = 0;
        return 0;
    }
}

static int connect_display(void)
{
    struct sockaddr_un addr;
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0)
        return -1;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, WIRE_SOCK_PATH, sizeof(addr.sun_path) - 1U);
    return connect(fd, (const struct sockaddr *)&addr, sizeof(addr));
}

static int probe_setup(uint8_t **extra_out, uint32_t *extra_len_out,
                       uint32_t *id_base, uint32_t *id_mask,
                       uint32_t *root, uint32_t *visual)
{
    uint8_t setup[12];
    uint8_t fixed[40];
    uint32_t extra_len;
    uint16_t vendor_len;
    uint8_t *extra;
    char vendor[64];
    uint32_t off;

    memset(setup, 0, sizeof(setup));
    setup[0] = 0x6c; /* LSBFirst */
    p16(setup + 2, 11);
    p16(setup + 4, 0);
    if (send_req(setup, 12) < 0 || read_exact(fixed, 40) < 0) {
        printf("FAIL x11wire setup read\n");
        return 1;
    }
    if (fixed[0] != 1) {
        printf("FAIL x11wire setup status=%u\n", (unsigned)fixed[0]);
        return 1;
    }
    extra_len = (uint32_t)g16(fixed + 6) * 4U;
    extra = (uint8_t *)malloc(extra_len + 1U);
    if (extra == NULL) {
        printf("FAIL x11wire setup alloc\n");
        return 1;
    }
    if (extra_len > 0U && read_exact(extra, extra_len) < 0) {
        printf("FAIL x11wire setup data\n");
        free(extra);
        return 1;
    }
    *id_base = g32(fixed + 12);
    *id_mask = g32(fixed + 16);
    vendor_len = g16(fixed + 24);
    if (vendor_len >= sizeof(vendor)) vendor_len = sizeof(vendor) - 1U;
    if (vendor_len > extra_len) vendor_len = (uint16_t)extra_len;
    memcpy(vendor, extra, vendor_len);
    vendor[vendor_len] = '\0';
    printf("REUNIX_X11_WIRE_SETUP proto=%u.%u release=%u vendor=%s base=0x%x mask=0x%x\n",
           g16(fixed + 2), g16(fixed + 4), g32(fixed + 8), vendor, *id_base, *id_mask);
    if (g16(fixed + 2) != 11U || strcmp(vendor, "ReUnix X11") != 0)
        failures++;
    off = pad4(vendor_len) + (uint32_t)fixed[29] * 8U;
    if (fixed[28] < 1U || off + 40U > extra_len) {
        printf("FAIL x11wire screen block\n");
        free(extra);
        return 1;
    }
    *root = g32(extra + off + 0);
    *visual = g32(extra + off + 32);
    printf("REUNIX_X11_WIRE_SCREEN root=0x%x %ux%u visual=0x%x depth=%u\n",
           *root, g16(extra + off + 20), g16(extra + off + 22), *visual,
           (unsigned)extra[off + 38]);
    if (*root == 0U || g16(extra + off + 20) < 640U || g16(extra + off + 22) < 480U)
        failures++;
    *extra_out = extra;
    *extra_len_out = extra_len;
    return 0;
}

static int probe_atom(void)
{
    const char *name = "REUNIX_WIRE_PROBE";
    uint32_t n = (uint32_t)strlen(name);
    uint32_t total = 8U + pad4(n);
    uint8_t *req = (uint8_t *)calloc(1, total);
    uint8_t pkt[32];
    uint32_t atom = 0;
    if (req == NULL)
        return 1;
    req[0] = 16;
    p16(req + 2, (uint16_t)(total / 4U));
    p16(req + 4, (uint16_t)n);
    memcpy(req + 8, name, n);
    if (send_req(req, total) < 0 || read_packet(pkt, NULL, 0, NULL) != 0) {
        printf("FAIL x11wire intern_atom\n");
        failures++;
    } else {
        atom = g32(pkt + 8);
        printf("PASS x11wire intern_atom atom=%u\n", atom);
        if (atom == 0U) failures++;
    }
    free(req);
    if (atom != 0U) {
        uint8_t q[8];
        uint8_t buf[128];
        uint32_t el = 0;
        memset(q, 0, sizeof(q));
        q[0] = 17;
        p16(q + 2, 2U);
        p32(q + 4, atom);
        memset(buf, 0, sizeof(buf));
        if (send_req(q, 8U) < 0 || read_packet(pkt, buf, sizeof(buf), &el) != 0 ||
            g16(pkt + 8) != n || memcmp(buf, name, n) != 0) {
            printf("FAIL x11wire get_atom_name\n");
            failures++;
        } else {
            printf("PASS x11wire get_atom_name\n");
        }
    }
    return 0;
}

static int probe_window(uint32_t id_base, uint32_t root, uint32_t visual)
{
    uint32_t wid = id_base | 0x101U;
    uint8_t req[40];
    uint8_t pkt[32];
    uint8_t ex[32];
    uint32_t el = 0;
    memset(req, 0, sizeof(req));
    req[0] = 1;
    req[1] = 0;
    p16(req + 2, 10U);
    p32(req + 4, wid);
    p32(req + 8, root);
    p16(req + 12, 40);
    p16(req + 14, 40);
    p16(req + 16, 200);
    p16(req + 18, 120);
    p16(req + 20, 0);
    p16(req + 22, 1);
    p32(req + 24, visual);
    p32(req + 28, 0x00000002U | 0x00000200U);
    p32(req + 32, 0x001a2230U);
    p32(req + 36, 1U);
    if (send_req(req, 40U) < 0) {
        printf("FAIL x11wire create_window send\n");
        failures++;
    }
    memset(req, 0, sizeof(req));
    req[0] = 8;
    p16(req + 2, 2U);
    p32(req + 4, wid);
    send_req(req, 8U);
    memset(req, 0, sizeof(req));
    req[0] = 14;
    p16(req + 2, 2U);
    p32(req + 4, wid);
    if (send_req(req, 8U) < 0 || read_packet(pkt, ex, sizeof(ex), &el) != 0 ||
        g16(pkt + 16) != 200 || g16(pkt + 18) != 120) {
        printf("FAIL x11wire window_geometry\n");
        failures++;
    } else {
        printf("PASS x11wire window_geometry 200x120\n");
    }
    memset(req, 0, sizeof(req));
    req[0] = 4;
    p16(req + 2, 2U);
    p32(req + 4, wid);
    send_req(req, 8U);
    return 0;
}

static int probe_property(uint32_t root)
{
    uint8_t req[40];
    uint8_t pkt[32];
    uint8_t ex[64];
    uint32_t el = 0;
    const char *title = "Wire Probe";
    uint32_t n = (uint32_t)strlen(title);
    memset(req, 0, sizeof(req));
    req[0] = 18;
    p16(req + 2, (uint16_t)((24U + pad4(n)) / 4U));
    p32(req + 4, root);
    p32(req + 8, 39U);
    p32(req + 12, 31U);
    req[16] = 8;
    p32(req + 20, n);
    memcpy(req + 24, title, n);
    send_req(req, 24U + pad4(n));
    memset(req, 0, sizeof(req));
    req[0] = 20;
    p16(req + 2, 6U);
    p32(req + 4, root);
    p32(req + 8, 39U);
    p32(req + 12, 31U);
    if (send_req(req, 24U) < 0 || read_packet(pkt, ex, sizeof(ex), &el) != 0 ||
        g32(pkt + 16) != n || memcmp(ex, title, n) != 0) {
        printf("FAIL x11wire property_roundtrip\n");
        failures++;
    } else {
        printf("PASS x11wire property_roundtrip\n");
    }
    memset(req, 0, sizeof(req));
    req[0] = 19;
    p16(req + 2, 3U);
    p32(req + 4, root);
    p32(req + 8, 39U);
    send_req(req, 12U);
    return 0;
}

static int probe_extension(const char *name, int check_randr_version)
{
    uint32_t n = (uint32_t)strlen(name);
    uint32_t total = 8U + pad4(n);
    uint8_t req[64];
    uint8_t pkt[32];
    memset(req, 0, sizeof(req));
    req[0] = 98;
    p16(req + 2, (uint16_t)(total / 4U));
    p16(req + 4, (uint16_t)n);
    memcpy(req + 8, name, n);
    if (send_req(req, total) < 0 || read_packet(pkt, NULL, 0, NULL) != 0 || pkt[1] != 1) {
        printf("FAIL x11wire query_extension %s\n", name);
        failures++;
        return 1;
    }
    printf("PASS x11wire query_extension %s major=%u\n", name, (unsigned)pkt[8]);
    if (check_randr_version) {
        uint8_t rr[12];
        memset(rr, 0, sizeof(rr));
        rr[0] = pkt[8];
        rr[1] = 0;
        p16(rr + 2, 3U);
        p32(rr + 4, 1U);
        p32(rr + 8, 2U);
        if (send_req(rr, 12U) < 0 || read_packet(pkt, NULL, 0, NULL) != 0 ||
            g32(pkt + 8) != 1U || g32(pkt + 12) != 2U) {
            printf("FAIL x11wire randr_version\n");
            failures++;
        } else {
            printf("PASS x11wire randr_version 1.2\n");
        }
    }
    return 0;
}

static int probe_render(uint32_t id_base, uint32_t root)
{
    uint8_t req[64];
    uint8_t pkt[32];
    uint8_t ext_major;

    {
        uint32_t n = 6U;
        uint32_t total = 8U + pad4(n);
        memset(req, 0, sizeof(req));
        req[0] = 98;
        p16(req + 2, (uint16_t)(total / 4U));
        p16(req + 4, (uint16_t)n);
        memcpy(req + 8, "RENDER", n);
        if (send_req(req, total) < 0 || read_packet(pkt, NULL, 0, NULL) != 0 || pkt[1] != 1) {
            printf("FAIL x11wire query_extension RENDER\n");
            failures++;
            return 1;
        }
        ext_major = pkt[8];
        printf("PASS x11wire query_extension RENDER major=%u\n", (unsigned)ext_major);
    }
    memset(req, 0, sizeof(req));
    req[0] = ext_major;
    req[1] = 0;
    p16(req + 2, 3U);
    p32(req + 4, 0U);
    p32(req + 8, 11U);
    if (send_req(req, 12U) < 0 || read_packet(pkt, NULL, 0, NULL) != 0 ||
        g32(pkt + 8) != 0U || g32(pkt + 12) != 11U) {
        printf("FAIL x11wire render_version\n");
        failures++;
        return 1;
    }
    printf("PASS x11wire render_version 0.11\n");
    memset(req, 0, sizeof(req));
    req[0] = ext_major;
    req[1] = 4;
    p16(req + 2, 5U);
    p32(req + 4, id_base + 0x100U);
    p32(req + 8, root);
    p32(req + 12, 0U);
    p32(req + 16, 0U);
    if (send_req(req, 20U) < 0) {
        printf("FAIL x11wire render_create_picture\n");
        failures++;
        return 1;
    }
    memset(req, 0, sizeof(req));
    req[0] = ext_major;
    req[1] = 26;
    p16(req + 2, 7U);
    p32(req + 8, id_base + 0x100U);
    p16(req + 12, 0xff00U);
    p16(req + 14, 0U);
    p16(req + 16, 0U);
    p16(req + 18, 0xffffU);
    p16(req + 20, 40U);
    p16(req + 22, 40U);
    p16(req + 24, 32U);
    p16(req + 26, 32U);
    if (send_req(req, 28U) < 0) {
        printf("FAIL x11wire render_fill_rectangles\n");
        failures++;
        return 1;
    }
    memset(req, 0, sizeof(req));
    req[0] = 43;
    p16(req + 2, 1U);
    if (send_req(req, 4U) < 0 || read_packet(pkt, NULL, 0, NULL) != 0 || pkt[0] != 1) {
        printf("FAIL x11wire render_sync\n");
        failures++;
        return 1;
    }
    printf("PASS x11wire render_create_fill_sync\n");
    return 0;
}

int main(void)
{
    uint8_t *extra = NULL;
    uint32_t extra_len = 0;
    uint32_t id_base = 0;
    uint32_t id_mask = 0;
    uint32_t root = 0;
    uint32_t visual = 0;

    if (connect_display() < 0) {
        printf("FAIL x11wire connect\n");
        return 1;
    }
    if (probe_setup(&extra, &extra_len, &id_base, &id_mask, &root, &visual) != 0) {
        close(fd);
        return 1;
    }
    free(extra);
    probe_atom();
    probe_window(id_base, root, visual);
    probe_property(root);
    probe_extension("SHAPE", 0);
    probe_extension("RANDR", 1);
    probe_render(id_base, root);
    close(fd);
    if (failures == 0) {
        printf("REUNIX_X11_WIRE_OK\n");
        return 0;
    }
    printf("REUNIX_X11_WIRE_FAILURES %d\n", failures);
    return 1;
}
