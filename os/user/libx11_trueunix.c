/* ReUnix project code; not part of original Research Unix V7.
 * Real X11 wire-protocol libX11 client library for ReUnix, speaking the core
 * protocol and the SHAPE, RANDR and RENDER extension subsets to
 * /usr/bin/Xorg over AF_UNIX (/usr/reunix-x11.sock, display :0). */

#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/Xutil.h>
#include <X11/extensions/shape.h>
#include <X11/extensions/Xrandr.h>
#include <X11/extensions/Xrender.h>
#include "x11_wire.h"

#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define X_EV_QUEUE_CAP 64
#define X_REPLY_CAP 2048

struct _XGC {
    uint32_t id;
    uint32_t fg;
    uint32_t bg;
    int line_width;
};

struct _XDisplayScreen {
    int width;
    int height;
    int depth;
    uint32_t root;
    uint32_t colormap;
    uint32_t white;
    uint32_t black;
    uint32_t visual;
    uint32_t max_req_len;
};

struct _XDisplayExt {
    int shape_op;
    int shape_ev;
    int shape_err;
    int randr_op;
    int randr_ev;
    int randr_err;
    int render_op;
    int render_ev;
    int render_err;
    int ext_queried;
};

struct _XDisplayQueue {
    uint8_t evq[X_EV_QUEUE_CAP][32];
    int ev_head;
    int ev_tail;
    int ev_count;
};

struct _XDisplay {
    int fd;
    uint32_t next_seq;
    uint32_t id_base;
    uint32_t id_mask;
    uint32_t next_id;
    struct _XDisplayScreen scr;
    struct _XDisplayExt ext;
    struct _XDisplayQueue q;
};

/* ---------- transport ---------- */

static int x_write_all(int fd, const void *buf, uint32_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    uint32_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, p + off, len - off, 0);
        if (n <= 0)
            return -1;
        off += (uint32_t)n;
    }
    return 0;
}

static int x_read_exact(int fd, void *buf, uint32_t len, int timeout_ms)
{
    uint8_t *p = (uint8_t *)buf;
    uint32_t off = 0;
    while (off < len) {
        struct pollfd pfd;
        ssize_t n;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        if (poll(&pfd, 1, timeout_ms) <= 0)
            return -1;
        n = recv(fd, p + off, len - off, 0);
        if (n <= 0)
            return -1;
        off += (uint32_t)n;
    }
    return 0;
}

static void push_event(Display *d, const uint8_t pkt[32])
{
    if (d->q.ev_count >= X_EV_QUEUE_CAP)
        return;
    memcpy(d->q.evq[d->q.ev_tail], pkt, 32);
    d->q.ev_tail = (d->q.ev_tail + 1) % X_EV_QUEUE_CAP;
    d->q.ev_count++;
}

static int reply_discard(Display *d, uint32_t extra)
{
    uint8_t discard[64];
    while (extra > 0U) {
        uint32_t chunk = extra < sizeof(discard) ? extra : (uint32_t)sizeof(discard);
        if (x_read_exact(d->fd, discard, chunk, 4000) < 0)
            return -1;
        extra -= chunk;
    }
    return 0;
}

static int consume_reply_packet(Display *d, uint32_t seq, uint8_t *pkt, uint8_t *out, uint32_t out_cap)
{
    uint32_t extra;
    int want;

    if (pkt[0] == 0)
        return xw_u16(pkt + 2) == (uint16_t)seq ? -2 : 1;
    if (pkt[0] != 1) {
        push_event(d, pkt);
        return 1;
    }
    want = xw_u16(pkt + 2) == (uint16_t)seq;
    extra = xw_u32(pkt + 4) * 4U;
    if (want && extra == 0U) {
        if (out != NULL && out_cap >= 32U)
            memcpy(out, pkt, 32);
        return 0;
    }
    if (want && out != NULL && out_cap >= 32U + extra) {
        memcpy(out, pkt, 32);
        return x_read_exact(d->fd, out + 32, extra, 4000) < 0 ? -1 : 0;
    }
    if (reply_discard(d, extra) < 0)
        return -1;
    return want ? -3 : 1;
}

static int wait_reply(Display *d, uint32_t seq, uint8_t *out, uint32_t out_cap)
{
    for (;;) {
        uint8_t pkt[32];
        int r;

        if (x_read_exact(d->fd, pkt, 32, 4000) < 0)
            return -1;
        r = consume_reply_packet(d, seq, pkt, out, out_cap);
        if (r != 1)
            return r;
    }
}

static uint32_t send_request(Display *d, const uint8_t *req, uint32_t len)
{
    uint32_t seq = d->next_seq++;
    x_write_all(d->fd, req, len);
    return seq;
}

static uint32_t x_alloc_id(Display *d)
{
    if (d->next_id == 0U)
        d->next_id = d->id_base;
    return d->id_base | (d->next_id++ & d->id_mask);
}

static void x_request_u32_1(Display *d, uint8_t op, uint32_t a)
{
    uint8_t req[8];
    memset(req, 0, sizeof(req));
    req[0] = op;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, a);
    send_request(d, req, 8U);
}

static void x_request_two(Display *d, uint8_t op, uint32_t a, uint32_t b)
{
    uint8_t req[12];
    memset(req, 0, sizeof(req));
    req[0] = op;
    xw_put16(req + 2, 3U);
    xw_put32(req + 4, a);
    xw_put32(req + 8, b);
    send_request(d, req, 12U);
}

/* ---------- connection setup ---------- */

Display *XOpenDisplay(const char *display_name)
{
    struct sockaddr_un addr;
    Display *d;
    int fd;
    uint8_t setup[12];
    uint8_t hdr[40];
    uint8_t *sdata;
    uint32_t slen;
    uint32_t off;
    uint32_t vendor_len;
    uint32_t nformats;
    uint32_t nscreens;
    uint32_t i;

    (void)display_name;
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0)
        return NULL;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, X11_SOCK_PATH, sizeof(addr.sun_path) - 1U);
    if (connect(fd, (const struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return NULL;
    }
    memset(setup, 0, sizeof(setup));
    setup[0] = 0x6cU; /* LSBFirst */
    xw_put16(setup + 2, X11_PROTO_MAJOR);
    xw_put16(setup + 4, X11_PROTO_MINOR);
    if (x_write_all(fd, setup, 12U) < 0) {
        close(fd);
        return NULL;
    }
    if (x_read_exact(fd, hdr, 40U, 4000) < 0) {
        close(fd);
        return NULL;
    }
    if (hdr[0] != 1U) {
        close(fd);
        return NULL;
    }
    slen = (uint32_t)xw_u16(hdr + 6) * 4U;
    sdata = (uint8_t *)malloc(slen + 1U);
    if (sdata == NULL) {
        close(fd);
        return NULL;
    }
    if (slen > 0U && x_read_exact(fd, sdata, slen, 4000) < 0) {
        free(sdata);
        close(fd);
        return NULL;
    }
    d = (Display *)calloc(1, sizeof(Display));
    if (d == NULL) {
        free(sdata);
        close(fd);
        return NULL;
    }
    d->fd = fd;
    d->next_seq = 1U;
    d->id_base = xw_u32(hdr + 12);
    d->id_mask = xw_u32(hdr + 16);
    vendor_len = xw_u16(hdr + 24);
    d->scr.max_req_len = (uint32_t)xw_u16(hdr + 26) * 4U;
    nscreens = hdr[28];
    nformats = hdr[29];
    off = xw_pad4(vendor_len) + nformats * 8U;
    if (nscreens > 0U && off + 40U <= slen) {
        d->scr.root = xw_u32(sdata + off + 0);
        d->scr.colormap = xw_u32(sdata + off + 4);
        d->scr.white = xw_u32(sdata + off + 8);
        d->scr.black = xw_u32(sdata + off + 12);
        d->scr.width = xw_u16(sdata + off + 20);
        d->scr.height = xw_u16(sdata + off + 22);
        d->scr.visual = xw_u32(sdata + off + 32);
        d->scr.depth = sdata[off + 38];
    }
    free(sdata);
    (void)i;
    return d;
}

int XCloseDisplay(Display *display)
{
    if (display == NULL)
        return 0;
    if (display->fd >= 0) {
        close(display->fd);
    }
    free(display);
    return 0;
}

int XDefaultScreen(Display *display) { (void)display; return 0; }
Window XRootWindow(Display *display, int screen_number) { (void)screen_number; return display ? display->scr.root : X11_ROOT_WINDOW; }
Colormap XDefaultColormap(Display *display, int screen_number) { (void)screen_number; return display ? display->scr.colormap : X11_DEFAULT_COLORMAP; }
uint32_t XBlackPixel(Display *display, int screen_number) { (void)screen_number; return display ? display->scr.black : 0U; }
uint32_t XWhitePixel(Display *display, int screen_number) { (void)screen_number; return display ? display->scr.white : 0xffffffU; }
int XDisplayWidth(Display *display, int screen_number) { (void)screen_number; return display ? display->scr.width : 0; }
int XDisplayHeight(Display *display, int screen_number) { (void)screen_number; return display ? display->scr.height : 0; }
int XFree(void *data)
{
    free(data);
    return 0;
}

/* ---------- atoms and properties ---------- */

Atom XInternAtom(Display *display, const char *atom_name, Bool only_if_exists)
{
    uint8_t req[256];
    uint8_t rep[32];
    uint32_t n = atom_name ? (uint32_t)strlen(atom_name) : 0U;
    uint32_t total;
    if (display == NULL)
        return 0U;
    if (n > 200U)
        n = 200U;
    total = 8U + xw_pad4(n);
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_INTERN_ATOM;
    req[1] = only_if_exists ? 1U : 0U;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    xw_put16(req + 4, (uint16_t)n);
    if (n > 0U)
        memcpy(req + 8, atom_name, n);
    if (wait_reply(display, send_request(display, req, total), rep, sizeof(rep)) < 0)
        return 0U;
    return (Atom)xw_u32(rep + 8);
}

int XInternAtoms(Display *display, char **names, int count, Bool only_if_exists, Atom *atoms_return)
{
    for (int i = 0; i < count; i++)
        atoms_return[i] = XInternAtom(display, names[i], only_if_exists);
    return 1;
}

char *XGetAtomName(Display *display, Atom atom)
{
    uint8_t req[8];
    uint8_t rep[32 + 256];
    uint32_t n;
    char *out;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GET_ATOM_NAME;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, atom);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return NULL;
    n = xw_u16(rep + 8);
    out = (char *)malloc(n + 1U);
    if (out == NULL)
        return NULL;
    memcpy(out, rep + 32, n);
    out[n] = '\0';
    return out;
}

int XChangeProperty(Display *display, Window w, Atom property, Atom type,
                    int format, int mode, const unsigned char *data, int nelements)
{
    uint32_t nbytes = (uint32_t)nelements * (uint32_t)(format / 8);
    uint32_t total = 24U + xw_pad4(nbytes);
    uint8_t *req = (uint8_t *)malloc(total);
    if (req == NULL || display == NULL)
        return 0;
    memset(req, 0, total);
    req[0] = X11_OP_CHANGE_PROPERTY;
    req[1] = (uint8_t)mode;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    xw_put32(req + 4, w);
    xw_put32(req + 8, property);
    xw_put32(req + 12, type);
    req[16] = (uint8_t)format;
    xw_put32(req + 20, (uint32_t)nelements);
    if (nbytes > 0U && data != NULL)
        memcpy(req + 24, data, nbytes);
    send_request(display, req, total);
    free(req);
    return 1;
}

int XDeleteProperty(Display *display, Window w, Atom property)
{
    uint8_t req[12];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_DELETE_PROPERTY;
    xw_put16(req + 2, 3U);
    xw_put32(req + 4, w);
    xw_put32(req + 8, property);
    send_request(display, req, 12U);
    return 1;
}

int XGetWindowProperty(Display *display, Window w, Atom property,
                       long long_offset, long long_length, Bool del, Atom req_type,
                       Atom *actual_type_return, int *actual_format_return,
                       unsigned long *nitems_return, unsigned long *bytes_after_return,
                       unsigned char **prop_return)
{
    uint8_t req[24];
    uint8_t *rep;
    uint32_t rep_cap = 32U + 1024U;
    int rc;

    if (actual_type_return) *actual_type_return = None;
    if (actual_format_return) *actual_format_return = 0;
    if (nitems_return) *nitems_return = 0;
    if (bytes_after_return) *bytes_after_return = 0;
    if (prop_return) *prop_return = NULL;
    if (display == NULL)
        return 1;
    rep = (uint8_t *)malloc(rep_cap);
    if (rep == NULL)
        return 1;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GET_PROPERTY;
    req[1] = del ? 1U : 0U;
    xw_put16(req + 2, 6U);
    xw_put32(req + 4, w);
    xw_put32(req + 8, property);
    xw_put32(req + 12, req_type);
    xw_put32(req + 16, (uint32_t)long_offset);
    xw_put32(req + 20, (uint32_t)long_length);
    rc = wait_reply(display, send_request(display, req, 24U), rep, rep_cap);
    if (rc < 0) {
        free(rep);
        return 1;
    }
    if (actual_type_return) *actual_type_return = (Atom)xw_u32(rep + 8);
    if (actual_format_return) *actual_format_return = rep[1];
    if (bytes_after_return) *bytes_after_return = (unsigned long)xw_u32(rep + 12);
    if (nitems_return) *nitems_return = (unsigned long)xw_u32(rep + 16);
    if (prop_return) {
        uint32_t extra = xw_u32(rep + 4) * 4U;
        unsigned char *p = (unsigned char *)malloc(extra > 0U ? extra : 1U);
        if (p != NULL) {
            if (extra > 0U)
                memcpy(p, rep + 32, extra);
            p[0] = extra > 0U ? p[0] : 0U;
            *prop_return = p;
        }
    }
    free(rep);
    return 0;
}

int XListProperties(Display *display, Window w, int *nprops_return)
{
    uint8_t req[8];
    uint8_t rep[32 + 64 * 4];
    int n;
    if (nprops_return) *nprops_return = 0;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_LIST_PROPERTIES;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, w);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return 0;
    n = (int)xw_u32(rep + 4);
    if (nprops_return) *nprops_return = n;
    for (int i = 0; i < n; i++)
        (void)i;
    return n;
}

int XStoreName(Display *display, Window w, const char *window_name)
{
    int n = window_name ? (int)strlen(window_name) : 0;
    return XChangeProperty(display, w, XA_WM_NAME, XA_STRING, 8, PropModeReplace,
                           (const unsigned char *)window_name, n);
}

int XFetchName(Display *display, Window w, char **window_name_return)
{
    Atom type = None;
    int format = 0;
    unsigned long nitems = 0;
    unsigned long after = 0;
    unsigned char *data = NULL;
    char *out;
    if (window_name_return == NULL)
        return 0;
    *window_name_return = NULL;
    if (XGetWindowProperty(display, w, XA_WM_NAME, 0, 64, False, XA_STRING,
                           &type, &format, &nitems, &after, &data) != Success ||
        data == NULL || format != 8)
        return 0;
    out = (char *)malloc(nitems + 1U);
    if (out == NULL) {
        free(data);
        return 0;
    }
    memcpy(out, data, nitems);
    out[nitems] = '\0';
    free(data);
    *window_name_return = out;
    return 1;
}

int XSetWMProtocols(Display *display, Window w, Atom *protocols, int count)
{
    Atom wm_protocols = XInternAtom(display, "WM_PROTOCOLS", False);
    return XChangeProperty(display, w, wm_protocols, XA_ATOM, 32, PropModeReplace,
                           (const unsigned char *)protocols, count);
}

int XSetWMNormalHints(Display *display, Window w, XSizeHints *hints)
{
    uint32_t data[18];
    memset(data, 0, sizeof(data));
    if (hints != NULL) {
        data[0] = (uint32_t)0x3f;
        data[1] = (uint32_t)hints->x;
        data[2] = (uint32_t)hints->y;
        data[3] = (uint32_t)hints->width;
        data[4] = (uint32_t)hints->height;
        data[5] = (uint32_t)hints->min_width;
        data[6] = (uint32_t)hints->min_height;
        data[7] = (uint32_t)hints->max_width;
        data[8] = (uint32_t)hints->max_height;
        data[9] = (uint32_t)hints->width_inc;
        data[10] = (uint32_t)hints->height_inc;
        data[11] = (uint32_t)hints->min_aspect_x;
        data[12] = (uint32_t)hints->min_aspect_y;
        data[13] = (uint32_t)hints->max_aspect_x;
        data[14] = (uint32_t)hints->max_aspect_y;
        data[15] = (uint32_t)hints->base_width;
        data[16] = (uint32_t)hints->base_height;
        data[17] = (uint32_t)hints->win_gravity;
    }
    return XChangeProperty(display, w, XA_WM_NORMAL_HINTS, XA_WM_SIZE_HINTS, 32,
                           PropModeReplace, (const unsigned char *)data, 18);
}

/* ---------- windows ---------- */

Window XCreateWindow(Display *display, Window parent, int x, int y, /* NOSONAR: Xlib ABI signature */
                     unsigned int width, unsigned int height, unsigned int border_width,
                     int depth, unsigned int wclass, void *visual,
                     unsigned long valuemask, void *attributes)
{
    uint8_t req[32 + 64];
    uint32_t off = 32U;
    uint32_t wid;
    unsigned int mask = (unsigned int)valuemask;
    uint32_t *attrs = (uint32_t *)attributes;
    if (display == NULL)
        return None;
    wid = x_alloc_id(display);
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CREATE_WINDOW;
    req[1] = (uint8_t)depth;
    xw_put32(req + 4, wid);
    xw_put32(req + 8, parent);
    xw_put16(req + 12, (uint16_t)(int16_t)x);
    xw_put16(req + 14, (uint16_t)(int16_t)y);
    xw_put16(req + 16, (uint16_t)width);
    xw_put16(req + 18, (uint16_t)height);
    xw_put16(req + 20, (uint16_t)border_width);
    xw_put16(req + 22, (uint16_t)wclass);
    xw_put32(req + 24, visual ? (uint32_t)(uintptr_t)visual : display->scr.visual);
    xw_put32(req + 28, mask);
    if (attrs != NULL) {
        for (int bit = 0; bit < 15U; bit++) {
            if (mask & (1U << bit)) {
                xw_put32(req + off, attrs[0]);
                attrs++;
                off += 4U;
            }
        }
    }
    xw_put16(req + 2, (uint16_t)(off / 4U));
    send_request(display, req, off);
    return wid;
}

Window XCreateSimpleWindow(Display *display, Window parent, int x, int y, /* NOSONAR: Xlib ABI signature */
                           unsigned int width, unsigned int height,
                           unsigned int border_width, uint32_t border, uint32_t background)
{
    uint8_t req[64];
    uint32_t wid;
    if (display == NULL)
        return None;
    wid = x_alloc_id(display);
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CREATE_WINDOW;
    req[1] = 0;
    xw_put16(req + 2, 10U);
    xw_put32(req + 4, wid);
    xw_put32(req + 8, parent);
    xw_put16(req + 12, (uint16_t)(int16_t)x);
    xw_put16(req + 14, (uint16_t)(int16_t)y);
    xw_put16(req + 16, (uint16_t)width);
    xw_put16(req + 18, (uint16_t)height);
    xw_put16(req + 20, (uint16_t)border_width);
    xw_put16(req + 22, InputOutput);
    xw_put32(req + 24, display->scr.visual);
    xw_put32(req + 28, X11_CW_BACK_PIXEL | X11_CW_BORDER_PIXEL);
    xw_put32(req + 32, background);
    xw_put32(req + 36, border);
    /* None of the reply-less requests wait for a reply on the wire; the server
     * sends no reply for CreateWindow, so use the id directly. */
    send_request(display, req, 40U);
    (void)0;
    return wid;
}

int XDestroyWindow(Display *display, Window w) { x_request_u32_1(display, X11_OP_DESTROY_WINDOW, w); return 1; }
int XDestroySubwindows(Display *display, Window w) { x_request_u32_1(display, X11_OP_DESTROY_SUBWINDOWS, w); return 1; }
int XMapWindow(Display *display, Window w) { x_request_u32_1(display, X11_OP_MAP_WINDOW, w); return 1; }
int XMapSubwindows(Display *display, Window w) { x_request_u32_1(display, X11_OP_MAP_SUBWINDOWS, w); return 1; }
int XUnmapWindow(Display *display, Window w) { x_request_u32_1(display, X11_OP_UNMAP_WINDOW, w); return 1; }

int XSelectInput(Display *display, Window w, long event_mask)
{
    uint8_t req[16];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CHANGE_WINDOW_ATTRS;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, w);
    xw_put32(req + 8, X11_CW_EVENT_MASK);
    xw_put32(req + 12, (uint32_t)event_mask);
    send_request(display, req, 16U);
    return 1;
}

int XConfigureWindow(Display *display, Window w, unsigned int value_mask, void *values)
{
    uint8_t req[64];
    uint32_t *vals = (uint32_t *)values;
    uint32_t off = 12U;
    if (values != NULL) {
        for (int bit = 0; bit < 7U; bit++) {
            if (value_mask & (1U << bit)) {
                xw_put32(req + off, vals[0]);
                vals++;
                off += 4U;
            }
        }
    }
    memset(req, 0, 12U);
    req[0] = X11_OP_CONFIGURE_WINDOW;
    xw_put16(req + 2, (uint16_t)(off / 4U));
    xw_put32(req + 4, w);
    xw_put16(req + 8, (uint16_t)value_mask);
    send_request(display, req, off);
    return 1;
}

int XMoveWindow(Display *display, Window w, int x, int y)
{
    uint32_t v[2];
    v[0] = (uint32_t)x;
    v[1] = (uint32_t)y;
    return XConfigureWindow(display, w, X11_CFG_X | X11_CFG_Y, v);
}

int XResizeWindow(Display *display, Window w, unsigned int width, unsigned int height)
{
    uint32_t v[2];
    v[0] = width;
    v[1] = height;
    return XConfigureWindow(display, w, X11_CFG_WIDTH | X11_CFG_HEIGHT, v);
}

int XMoveResizeWindow(Display *display, Window w, int x, int y, unsigned int width, unsigned int height)
{
    uint32_t v[4];
    v[0] = (uint32_t)x;
    v[1] = (uint32_t)y;
    v[2] = width;
    v[3] = height;
    return XConfigureWindow(display, w, X11_CFG_X | X11_CFG_Y | X11_CFG_WIDTH | X11_CFG_HEIGHT, v);
}

int XRaiseWindow(Display *display, Window w)
{
    uint32_t v = 0U;
    return XConfigureWindow(display, w, X11_CFG_STACK_MODE, &v);
}

int XLowerWindow(Display *display, Window w)
{
    uint32_t v = 1U;
    return XConfigureWindow(display, w, X11_CFG_STACK_MODE, &v);
}

int XReparentWindow(Display *display, Window w, Window parent, int x, int y)
{
    uint8_t req[16];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_REPARENT_WINDOW;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, w);
    xw_put32(req + 8, parent);
    xw_put16(req + 12, (uint16_t)(int16_t)x);
    xw_put16(req + 14, (uint16_t)(int16_t)y);
    send_request(display, req, 16U);
    return 1;
}

int XGetGeometry(Display *display, Drawable d, Window *root_return, int *x_return,
                 int *y_return, unsigned int *width_return, unsigned int *height_return,
                 unsigned int *border_width_return, unsigned int *depth_return)
{
    uint8_t req[8];
    uint8_t rep[32];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GET_GEOMETRY;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, d);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return 0;
    if (root_return) *root_return = (Window)xw_u32(rep + 8);
    if (x_return) *x_return = xw_i16(rep + 12);
    if (y_return) *y_return = xw_i16(rep + 14);
    if (width_return) *width_return = xw_u16(rep + 16);
    if (height_return) *height_return = xw_u16(rep + 18);
    if (border_width_return) *border_width_return = xw_u16(rep + 20);
    if (depth_return) *depth_return = rep[1];
    return 1;
}

int XGetWindowAttributes(Display *display, Window w, XWindowAttributes *a)
{
    uint8_t req[8];
    uint8_t rep[44];
    if (a == NULL)
        return 0;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GET_WINDOW_ATTRS;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, w);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return 0;
    memset(a, 0, sizeof(*a));
    a->visual = (VisualID)xw_u32(rep + 8);
    a->c_class = xw_u16(rep + 12);
    a->map_state = rep[26];
    a->override_redirect = rep[27];
    a->colormap = (Colormap)xw_u32(rep + 28);
    a->all_event_masks = (long)xw_u32(rep + 32);
    a->your_event_mask = (long)xw_u32(rep + 36);
    a->root = display ? display->scr.root : X11_ROOT_WINDOW;
    return 1;
}

int XQueryTree(Display *display, Window w, Window *root_return, Window *parent_return,
               Window **children_return, unsigned int *nchildren_return)
{
    uint8_t req[8];
    uint8_t rep[32 + 256];
    uint32_t n;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_QUERY_TREE;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, w);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return 0;
    if (root_return) *root_return = (Window)xw_u32(rep + 8);
    if (parent_return) *parent_return = (Window)xw_u32(rep + 12);
    n = xw_u16(rep + 16);
    if (nchildren_return) *nchildren_return = n;
    if (children_return != NULL) {
        Window *list = NULL;
        if (n > 0U) {
            list = (Window *)malloc(n * sizeof(Window));
            for (int i = 0; i < n; i++)
                list[i] = (Window)xw_u32(rep + 32 + i * 4U);
        }
        *children_return = list;
    }
    return 1;
}

int XTranslateCoordinates(Display *display, Window src, Window dst, int src_x, int src_y, /* NOSONAR: Xlib ABI signature */
                          int *dest_x, int *dest_y, Window *child_return)
{
    uint8_t req[16];
    uint8_t rep[32];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_TRANSLATE_COORDS;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, src);
    xw_put32(req + 8, dst);
    xw_put16(req + 12, (uint16_t)(int16_t)src_x);
    xw_put16(req + 14, (uint16_t)(int16_t)src_y);
    if (wait_reply(display, send_request(display, req, 16U), rep, sizeof(rep)) < 0)
        return 0;
    if (dest_x) *dest_x = xw_i16(rep + 12);
    if (dest_y) *dest_y = xw_i16(rep + 14);
    if (child_return) *child_return = (Window)xw_u32(rep + 8);
    return 1;
}

int XWarpPointer(Display *display, Window src, Window dst, int src_x, int src_y, /* NOSONAR: Xlib ABI signature */
                 unsigned int src_width, unsigned int src_height, int dest_x, int dest_y)
{
    uint8_t req[28];
    (void)src_x; (void)src_y;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_WARP_POINTER;
    xw_put16(req + 2, 7U);
    xw_put32(req + 4, src);
    xw_put32(req + 8, dst);
    xw_put16(req + 12, (uint16_t)src_x);
    xw_put16(req + 14, (uint16_t)src_y);
    xw_put16(req + 16, (uint16_t)src_width);
    xw_put16(req + 18, (uint16_t)src_height);
    xw_put16(req + 20, (uint16_t)(int16_t)dest_x);
    xw_put16(req + 22, (uint16_t)(int16_t)dest_y);
    send_request(display, req, 28U);
    return 1;
}

int XSetInputFocus(Display *display, Window focus, int revert_to, Time time)
{
    uint8_t req[12];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_SET_INPUT_FOCUS;
    req[1] = (uint8_t)revert_to;
    xw_put16(req + 2, 3U);
    xw_put32(req + 4, focus);
    xw_put32(req + 8, time);
    send_request(display, req, 12U);
    return 1;
}

int XGetInputFocus(Display *display, Window *focus_return, int *revert_to_return)
{
    uint8_t req[4];
    uint8_t rep[32];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GET_INPUT_FOCUS;
    xw_put16(req + 2, 1U);
    if (wait_reply(display, send_request(display, req, 4U), rep, sizeof(rep)) < 0)
        return 0;
    if (focus_return) *focus_return = (Window)xw_u32(rep + 8);
    if (revert_to_return) *revert_to_return = rep[1];
    return 1;
}

int XQueryPointer(Display *display, Window w, Window *root_return, Window *child_return, /* NOSONAR: Xlib ABI signature */
                  int *root_x, int *root_y, int *win_x, int *win_y, unsigned int *mask_return)
{
    uint8_t req[8];
    uint8_t rep[32];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_QUERY_POINTER;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, w);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return 0;
    if (root_return) *root_return = (Window)xw_u32(rep + 8);
    if (child_return) *child_return = (Window)xw_u32(rep + 12);
    if (root_x) *root_x = xw_i16(rep + 16);
    if (root_y) *root_y = xw_i16(rep + 18);
    if (win_x) *win_x = xw_i16(rep + 20);
    if (win_y) *win_y = xw_i16(rep + 22);
    if (mask_return) *mask_return = xw_u16(rep + 24);
    return 1;
}

int XGrabPointer(Display *display, Window grab_window, Bool owner_events, /* NOSONAR: Xlib ABI signature */
                 unsigned int event_mask, int pointer_mode, int keyboard_mode,
                 Window confine_to, Cursor cursor, Time time)
{
    uint8_t req[28];
    uint8_t rep[32];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GRAB_POINTER;
    req[1] = owner_events ? 1U : 0U;
    xw_put16(req + 2, 7U);
    xw_put32(req + 4, grab_window);
    xw_put16(req + 8, (uint16_t)event_mask);
    req[10] = (uint8_t)pointer_mode;
    req[11] = (uint8_t)keyboard_mode;
    xw_put32(req + 12, confine_to);
    xw_put32(req + 16, cursor);
    xw_put32(req + 20, time);
    if (wait_reply(display, send_request(display, req, 24U), rep, sizeof(rep)) < 0)
        return 1;
    return rep[1];
}

int XUngrabPointer(Display *display, Time time)
{
    uint8_t req[8];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_UNGRAB_POINTER;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, time);
    send_request(display, req, 8U);
    return 1;
}

int XGrabKeyboard(Display *display, Window grab_window, Bool owner_events,
                  int pointer_mode, int keyboard_mode, Time time)
{
    uint8_t req[16];
    uint8_t rep[32];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GRAB_KEYBOARD;
    req[1] = owner_events ? 1U : 0U;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, grab_window);
    xw_put32(req + 8, time);
    req[12] = (uint8_t)pointer_mode;
    req[13] = (uint8_t)keyboard_mode;
    if (wait_reply(display, send_request(display, req, 16U), rep, sizeof(rep)) < 0)
        return 1;
    return rep[1];
}

int XUngrabKeyboard(Display *display, Time time)
{
    uint8_t req[8];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_UNGRAB_KEYBOARD;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, time);
    send_request(display, req, 8U);
    return 1;
}

int XGrabServer(Display *display)
{
    uint8_t req[4];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GRAB_SERVER;
    xw_put16(req + 2, 1U);
    send_request(display, req, 4U);
    return 1;
}

int XUngrabServer(Display *display)
{
    uint8_t req[4];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_UNGRAB_SERVER;
    xw_put16(req + 2, 1U);
    send_request(display, req, 4U);
    return 1;
}

int XSetCloseDownMode(Display *display, int close_mode)
{
    uint8_t req[4];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_SET_CLOSE_DOWN_MODE;
    req[1] = (uint8_t)close_mode;
    xw_put16(req + 2, 1U);
    send_request(display, req, 4U);
    return 1;
}

int XKillClient(Display *display, XID resource)
{
    x_request_u32_1(display, X11_OP_KILL_CLIENT, resource);
    return 1;
}

int XClearWindow(Display *display, Window w)
{
    return XClearArea(display, w, 0, 0, 0, 0, False);
}

int XClearArea(Display *display, Window w, int x, int y,
               unsigned int width, unsigned int height, Bool exposures)
{
    uint8_t req[16];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CLEAR_AREA;
    req[1] = exposures ? 1U : 0U;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, w);
    xw_put16(req + 8, (uint16_t)(int16_t)x);
    xw_put16(req + 10, (uint16_t)(int16_t)y);
    xw_put16(req + 12, (uint16_t)width);
    xw_put16(req + 14, (uint16_t)height);
    send_request(display, req, 16U);
    return 1;
}

/* ---------- selections ---------- */

int XSetSelectionOwner(Display *display, Atom selection, Window owner, Time time)
{
    uint8_t req[16];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_SET_SELECTION_OWNER;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, owner);
    xw_put32(req + 8, selection);
    xw_put32(req + 12, time);
    send_request(display, req, 16U);
    return 1;
}

Window XGetSelectionOwner(Display *display, Atom selection)
{
    uint8_t req[8];
    uint8_t rep[32];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GET_SELECTION_OWNER;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, selection);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return None;
    return (Window)xw_u32(rep + 8);
}

int XConvertSelection(Display *display, Atom selection, Atom target, Atom property,
                      Window requestor, Time time)
{
    uint8_t req[24];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CONVERT_SELECTION;
    xw_put16(req + 2, 6U);
    xw_put32(req + 4, requestor);
    xw_put32(req + 8, selection);
    xw_put32(req + 12, target);
    xw_put32(req + 16, property);
    xw_put32(req + 20, time);
    send_request(display, req, 24U);
    return 1;
}

static void x_event_to_wire(const XEvent *e, uint8_t out[32])
{
    memset(out, 0, 32);
    out[0] = (uint8_t)e->type;
    switch (e->type) {
    case ClientMessage:
        out[1] = (uint8_t)e->xclient.format;
        xw_put32(out + 4, e->xclient.window);
        xw_put32(out + 8, (uint32_t)e->xclient.message_type);
        memcpy(out + 12, e->xclient.data.b, 20U);
        break;
    case SelectionNotify:
        xw_put32(out + 4, e->xselection.time);
        xw_put32(out + 8, e->xselection.requestor);
        xw_put32(out + 12, (uint32_t)e->xselection.selection);
        xw_put32(out + 16, (uint32_t)e->xselection.target);
        xw_put32(out + 20, (uint32_t)e->xselection.property);
        break;
    case SelectionRequest:
        xw_put32(out + 4, e->xselectionrequest.time);
        xw_put32(out + 8, e->xselectionrequest.owner);
        xw_put32(out + 12, e->xselectionrequest.requestor);
        xw_put32(out + 16, (uint32_t)e->xselectionrequest.selection);
        xw_put32(out + 20, (uint32_t)e->xselectionrequest.target);
        xw_put32(out + 24, (uint32_t)e->xselectionrequest.property);
        break;
    default:
        memcpy(out, e, 32U);
        break;
    }
}

int XSendEvent(Display *display, Window w, Bool propagate, long event_mask, XEvent *event_send)
{
    uint8_t req[44];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_SEND_EVENT;
    req[1] = propagate ? 1U : 0U;
    xw_put16(req + 2, 11U);
    xw_put32(req + 4, w);
    xw_put32(req + 8, (uint32_t)event_mask);
    if (event_send != NULL)
        x_event_to_wire(event_send, req + 12);
    send_request(display, req, 44U);
    return 1;
}

char *XFetchBuffer(Display *display, int *nbytes_return, int buffer)
{
    Atom type = None;
    int format = 0;
    unsigned long nitems = 0;
    unsigned long after = 0;
    unsigned char *data = NULL;
    Atom atom = (Atom)(X11_ATOM_CUT_BUFFER0 + (Atom)buffer);
    if (nbytes_return) *nbytes_return = 0;
    if (XGetWindowProperty(display, display->scr.root, atom, 0, 1024, False, XA_STRING,
                           &type, &format, &nitems, &after, &data) != Success ||
        data == NULL) {
        if (data) free(data);
        return NULL;
    }
    if (nbytes_return) *nbytes_return = (int)nitems;
    return (char *)data;
}

int XStoreBuffer(Display *display, const char *bytes, int nbytes, int buffer)
{
    Atom atom = (Atom)(X11_ATOM_CUT_BUFFER0 + (Atom)buffer);
    return XChangeProperty(display, display->scr.root, atom, XA_STRING, 8, PropModeReplace,
                           (const unsigned char *)bytes, nbytes);
}

char *XFetchBytes(Display *display, int *nbytes_return)
{
    return XFetchBuffer(display, nbytes_return, 0);
}

int XStoreBytes(Display *display, const char *bytes, int nbytes)
{
    return XStoreBuffer(display, bytes, nbytes, 0);
}

/* ---------- GC and drawing ---------- */

GC XCreateGC(Display *display, Drawable d, unsigned long valuemask, XGCValues *values)
{
    uint8_t req[64];
    uint32_t off = 16U;
    GC gc;
    uint32_t gid;
    unsigned long mask = 0;
    uint32_t fg = 0;
    uint32_t bg = 0;
    uint32_t line = 1;
    uint32_t func = GXcopy;
    uint32_t pm = 0xffffffffU;

    if (display == NULL)
        return NULL;
    gc = (GC)calloc(1, sizeof(struct _XGC));
    if (gc == NULL)
        return NULL;
    gid = x_alloc_id(display);
    if (values != NULL) {
        if (valuemask & GCFunction) { mask |= X11_GC_FUNCTION; func = values->function; }
        if (valuemask & GCPlaneMask) { mask |= X11_GC_PLANE_MASK; pm = values->plane_mask; }
        if (valuemask & GCForeground) { mask |= X11_GC_FOREGROUND; fg = values->foreground; }
        if (valuemask & GCBackground) { mask |= X11_GC_BACKGROUND; bg = values->background; }
        if (valuemask & GCLineWidth) { mask |= X11_GC_LINE_WIDTH; line = (uint32_t)values->line_width; }
    }
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CREATE_GC;
    xw_put32(req + 4, gid);
    xw_put32(req + 8, d);
    xw_put32(req + 12, mask);
    if (mask & X11_GC_FUNCTION) { xw_put32(req + off, func); off += 4U; }
    if (mask & X11_GC_PLANE_MASK) { xw_put32(req + off, pm); off += 4U; }
    if (mask & X11_GC_FOREGROUND) { xw_put32(req + off, fg); off += 4U; }
    if (mask & X11_GC_BACKGROUND) { xw_put32(req + off, bg); off += 4U; }
    if (mask & X11_GC_LINE_WIDTH) { xw_put32(req + off, line); off += 4U; }
    xw_put16(req + 2, (uint16_t)(off / 4U));
    send_request(display, req, off);
    gc->id = gid;
    gc->fg = fg;
    gc->bg = bg;
    gc->line_width = (int)line;
    return gc;
}

int XChangeGC(Display *display, GC gc, unsigned long valuemask, XGCValues *values)
{
    uint8_t req[64];
    uint32_t off = 12U;
    uint32_t gid;
    uint32_t mask = 0;
    if (display == NULL || values == NULL || gc == NULL)
        return 0;
    gid = gc->id;
    if (valuemask & GCForeground) { mask |= X11_GC_FOREGROUND; }
    if (valuemask & GCBackground) { mask |= X11_GC_BACKGROUND; }
    if (valuemask & GCLineWidth) { mask |= X11_GC_LINE_WIDTH; }
    if (valuemask & GCFunction) { mask |= X11_GC_FUNCTION; }
    if (valuemask & GCPlaneMask) { mask |= X11_GC_PLANE_MASK; }
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CHANGE_GC;
    xw_put32(req + 4, gid);
    xw_put32(req + 8, mask);
    if (mask & X11_GC_FUNCTION) { xw_put32(req + off, values->function); off += 4U; }
    if (mask & X11_GC_PLANE_MASK) { xw_put32(req + off, values->plane_mask); off += 4U; }
    if (mask & X11_GC_FOREGROUND) { xw_put32(req + off, values->foreground); off += 4U; }
    if (mask & X11_GC_BACKGROUND) { xw_put32(req + off, values->background); off += 4U; }
    if (mask & X11_GC_LINE_WIDTH) { xw_put32(req + off, (uint32_t)values->line_width); off += 4U; }
    xw_put16(req + 2, (uint16_t)(off / 4U));
    send_request(display, req, off);
    return 1;
}

int XCopyGC(Display *display, GC src, unsigned long valuemask, GC dest)
{
    uint8_t req[16];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_COPY_GC;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, src ? src->id : 0U);
    xw_put32(req + 8, dest ? dest->id : 0U);
    xw_put32(req + 12, (uint32_t)valuemask);
    send_request(display, req, 16U);
    return 1;
}

int XFreeGC(Display *display, GC gc)
{
    uint8_t req[8];
    if (display == NULL || gc == NULL)
        return 0;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_FREE_GC;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, gc->id);
    send_request(display, req, 8U);
    free(gc);
    return 1;
}

int XSetForeground(Display *display, GC gc, unsigned long foreground)
{
    uint8_t req[16];
    if (display == NULL || gc == NULL)
        return 0;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CHANGE_GC;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, gc->id);
    xw_put32(req + 8, X11_GC_FOREGROUND);
    xw_put32(req + 12, (uint32_t)foreground);
    send_request(display, req, 16U);
    return 1;
}

int XSetBackground(Display *display, GC gc, unsigned long background)
{
    uint8_t req[16];
    if (display == NULL || gc == NULL)
        return 0;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CHANGE_GC;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, gc->id);
    xw_put32(req + 8, X11_GC_BACKGROUND);
    xw_put32(req + 12, (uint32_t)background);
    send_request(display, req, 16U);
    return 1;
}

int XSetLineAttributes(Display *display, GC gc, unsigned int line_width, int line_style,
                       int cap_style, int join_style)
{
    uint8_t req[16];
    (void)line_style; (void)cap_style; (void)join_style;
    if (display == NULL || gc == NULL)
        return 0;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CHANGE_GC;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, gc->id);
    xw_put32(req + 8, X11_GC_LINE_WIDTH);
    xw_put32(req + 12, line_width);
    send_request(display, req, 16U);
    return 1;
}

int XFillRectangle(Display *display, Drawable d, GC gc, int x, int y,
                   unsigned int width, unsigned int height)
{
    uint8_t req[20];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_POLY_FILL_RECTANGLE;
    xw_put16(req + 2, 5U);
    xw_put32(req + 4, d);
    xw_put32(req + 8, gc ? gc->id : 0U);
    xw_put16(req + 12, (uint16_t)(int16_t)x);
    xw_put16(req + 14, (uint16_t)(int16_t)y);
    xw_put16(req + 16, (uint16_t)width);
    xw_put16(req + 18, (uint16_t)height);
    send_request(display, req, 20U);
    return 1;
}

int XDrawRectangle(Display *display, Drawable d, GC gc, int x, int y,
                   unsigned int width, unsigned int height)
{
    uint8_t req[20];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_POLY_RECTANGLE;
    xw_put16(req + 2, 5U);
    xw_put32(req + 4, d);
    xw_put32(req + 8, gc ? gc->id : 0U);
    xw_put16(req + 12, (uint16_t)(int16_t)x);
    xw_put16(req + 14, (uint16_t)(int16_t)y);
    xw_put16(req + 16, (uint16_t)width);
    xw_put16(req + 18, (uint16_t)height);
    send_request(display, req, 20U);
    return 1;
}

int XDrawLine(Display *display, Drawable d, GC gc, int x1, int y1, int x2, int y2)
{
    uint8_t req[20];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_POLY_LINE;
    xw_put16(req + 2, 5U);
    xw_put32(req + 4, d);
    xw_put32(req + 8, gc ? gc->id : 0U);
    xw_put16(req + 12, (uint16_t)(int16_t)x1);
    xw_put16(req + 14, (uint16_t)(int16_t)y1);
    xw_put16(req + 16, (uint16_t)(int16_t)x2);
    xw_put16(req + 18, (uint16_t)(int16_t)y2);
    send_request(display, req, 20U);
    return 1;
}

int XDrawPoint(Display *display, Drawable d, GC gc, int x, int y)
{
    uint8_t req[16];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_POLY_POINT;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, d);
    xw_put32(req + 8, gc ? gc->id : 0U);
    xw_put16(req + 12, (uint16_t)(int16_t)x);
    xw_put16(req + 14, (uint16_t)(int16_t)y);
    send_request(display, req, 16U);
    return 1;
}

static int x_image_text(Display *display, Drawable d, GC gc, int x, int y, /* NOSONAR: Xlib ABI signature */
                        const char *string, int length, uint8_t op)
{
    uint32_t n = length > 0 ? (uint32_t)length : 0U;
    uint32_t total = 16U + xw_pad4(n);
    uint8_t *req;
    if (n > 255U) n = 255U;
    total = 16U + xw_pad4(n);
    req = (uint8_t *)malloc(total);
    if (req == NULL)
        return 0;
    memset(req, 0, total);
    req[0] = op;
    req[1] = (uint8_t)n;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    xw_put32(req + 4, d);
    xw_put32(req + 8, gc ? gc->id : 0U);
    xw_put16(req + 12, (uint16_t)(int16_t)x);
    xw_put16(req + 14, (uint16_t)(int16_t)y);
    if (n > 0U && string != NULL)
        memcpy(req + 16, string, n);
    send_request(display, req, total);
    free(req);
    return 1;
}

int XDrawString(Display *display, Drawable d, GC gc, int x, int y,
                const char *string, int length)
{
    return x_image_text(display, d, gc, x, y, string, length, X11_OP_IMAGE_TEXT8);
}

int XDrawImageString(Display *display, Drawable d, GC gc, int x, int y,
                     const char *string, int length)
{
    return x_image_text(display, d, gc, x, y, string, length, X11_OP_IMAGE_TEXT8);
}

Pixmap XCreatePixmap(Display *display, Drawable d, unsigned int width,
                     unsigned int height, unsigned int depth)
{
    uint8_t req[16];
    uint32_t pid;
    if (display == NULL)
        return None;
    pid = x_alloc_id(display);
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_CREATE_PIXMAP;
    req[1] = (uint8_t)depth;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, pid);
    xw_put32(req + 8, d);
    xw_put16(req + 12, (uint16_t)width);
    xw_put16(req + 14, (uint16_t)height);
    send_request(display, req, 16U);
    return pid;
}

int XFreePixmap(Display *display, Pixmap pixmap)
{
    x_request_u32_1(display, X11_OP_FREE_PIXMAP, pixmap);
    return 1;
}

int XCopyArea(Display *display, Drawable src, Drawable dest, GC gc, /* NOSONAR: Xlib ABI signature */
              int src_x, int src_y, unsigned int width, unsigned int height,
              int dest_x, int dest_y)
{
    uint8_t req[28];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_COPY_AREA;
    xw_put16(req + 2, 7U);
    xw_put32(req + 4, src);
    xw_put32(req + 8, dest);
    xw_put32(req + 12, gc ? gc->id : 0U);
    xw_put16(req + 16, (uint16_t)(int16_t)src_x);
    xw_put16(req + 18, (uint16_t)(int16_t)src_y);
    xw_put16(req + 20, (uint16_t)(int16_t)dest_x);
    xw_put16(req + 22, (uint16_t)(int16_t)dest_y);
    xw_put16(req + 24, (uint16_t)width);
    xw_put16(req + 26, (uint16_t)height);
    send_request(display, req, 28U);
    return 1;
}

int XPutImage(Display *display, Drawable d, GC gc, void *image, /* NOSONAR: Xlib ABI signature */
              int src_x, int src_y, int dest_x, int dest_y,
              unsigned int width, unsigned int height)
{
    uint32_t total = 24U + width * height * 4U;
    uint8_t *req = (uint8_t *)malloc(total);
    uint32_t *src = (uint32_t *)image;
    (void)src_x;
    (void)src_y;
    if (req == NULL)
        return 0;
    memset(req, 0, total);
    req[0] = X11_OP_PUT_IMAGE;
    req[1] = ZPixmap;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    xw_put32(req + 4, d);
    xw_put32(req + 8, gc ? gc->id : 0U);
    xw_put16(req + 12, (uint16_t)width);
    xw_put16(req + 14, (uint16_t)height);
    xw_put16(req + 16, (uint16_t)(int16_t)dest_x);
    xw_put16(req + 18, (uint16_t)(int16_t)dest_y);
    req[20] = 0;
    req[21] = 24;
    for (int i = 0; i < width * height; i++)
        xw_put32(req + 24U + i * 4U, src ? src[i] : 0U);
    send_request(display, req, total);
    free(req);
    return 1;
}

int XAllocColor(Display *display, Colormap cmap, void *xcolor)
{
    typedef struct {
        unsigned long pixel;
        unsigned short red;
        unsigned short green;
        unsigned short blue;
        char flags;
        char pad;
    } xc_t;
    xc_t *c = (xc_t *)xcolor;
    uint8_t req[16];
    uint8_t rep[32];
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_ALLOC_COLOR;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, cmap);
    xw_put16(req + 8, c->red);
    xw_put16(req + 10, c->green);
    xw_put16(req + 12, c->blue);
    if (wait_reply(display, send_request(display, req, 16U), rep, sizeof(rep)) < 0)
        return 0;
    c->red = xw_u16(rep + 8);
    c->green = xw_u16(rep + 10);
    c->blue = xw_u16(rep + 12);
    c->pixel = xw_u32(rep + 16);
    return 1;
}

int XAllocNamedColor(Display *display, Colormap cmap, const char *colorname,
                     void *screen_def_return, void *exact_def_return)
{
    uint32_t n = colorname ? (uint32_t)strlen(colorname) : 0U;
    uint32_t total = 12U + xw_pad4(n);
    uint8_t *req = (uint8_t *)malloc(total);
    uint8_t rep[32];
    if (req == NULL)
        return 0;
    memset(req, 0, total);
    req[0] = X11_OP_ALLOC_NAMED_COLOR;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    xw_put32(req + 4, cmap);
    xw_put16(req + 8, (uint16_t)n);
    memcpy(req + 12, colorname, n);
    if (wait_reply(display, send_request(display, req, total), rep, sizeof(rep)) < 0) {
        free(req);
        return 0;
    }
    free(req);
    (void)screen_def_return;
    (void)exact_def_return;
    return 1;
}

int XLookupColor(Display *display, Colormap cmap, const char *colorname,
                 void *exact_def_return, void *screen_def_return)
{
    uint32_t n = colorname ? (uint32_t)strlen(colorname) : 0U;
    uint32_t total = 12U + xw_pad4(n);
    uint8_t *req = (uint8_t *)malloc(total);
    uint8_t rep[32];
    if (req == NULL)
        return 0;
    memset(req, 0, total);
    req[0] = X11_OP_LOOKUP_COLOR;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    xw_put32(req + 4, cmap);
    xw_put16(req + 8, (uint16_t)n);
    memcpy(req + 12, colorname, n);
    if (wait_reply(display, send_request(display, req, total), rep, sizeof(rep)) < 0) {
        free(req);
        return 0;
    }
    free(req);
    (void)exact_def_return;
    (void)screen_def_return;
    return 1;
}

/* ---------- events ---------- */

static void convert_event(Display *d, const uint8_t *p, XEvent *ev)
{
    memset(ev, 0, sizeof(*ev));
    ev->type = p[0];
    ev->xany.serial = xw_u16(p + 2);
    ev->xany.send_event = (p[1] & 0x80U) ? True : False;
    ev->xany.display = d;
    switch (p[0]) {
    case KeyPress:
    case KeyRelease:
    case ButtonPress:
    case ButtonRelease:
    case MotionNotify:
        ev->xkey.window = (Window)xw_u32(p + 12);
        ev->xkey.root = (Window)xw_u32(p + 8);
        ev->xkey.subwindow = (Window)xw_u32(p + 16);
        ev->xkey.time = xw_u32(p + 4);
        ev->xkey.x = xw_i16(p + 24);
        ev->xkey.y = xw_i16(p + 26);
        ev->xkey.x_root = xw_i16(p + 20);
        ev->xkey.y_root = xw_i16(p + 22);
        ev->xkey.state = xw_u16(p + 28);
        ev->xkey.keycode = p[1];
        ev->xkey.same_screen = p[30] ? True : False;
        if (p[0] == ButtonPress || p[0] == ButtonRelease)
            ev->xbutton.button = p[1];
        break;
    case Expose:
        ev->xexpose.window = (Window)xw_u32(p + 4);
        ev->xexpose.x = xw_u16(p + 8);
        ev->xexpose.y = xw_u16(p + 10);
        ev->xexpose.width = xw_u16(p + 12);
        ev->xexpose.height = xw_u16(p + 14);
        ev->xexpose.count = xw_u16(p + 16);
        break;
    case MapNotify:
        ev->xmap.event = (Window)xw_u32(p + 4);
        ev->xmap.window = (Window)xw_u32(p + 8);
        ev->xmap.override_redirect = p[12] ? True : False;
        break;
    case UnmapNotify:
        ev->xunmap.event = (Window)xw_u32(p + 4);
        ev->xunmap.window = (Window)xw_u32(p + 8);
        ev->xunmap.from_configure = p[12] ? True : False;
        break;
    case DestroyNotify:
        ev->xdestroywindow.event = (Window)xw_u32(p + 4);
        ev->xdestroywindow.window = (Window)xw_u32(p + 8);
        break;
    case ConfigureNotify:
        ev->xconfigure.event = (Window)xw_u32(p + 4);
        ev->xconfigure.window = (Window)xw_u32(p + 8);
        ev->xconfigure.above = (Window)xw_u32(p + 12);
        ev->xconfigure.x = xw_i16(p + 16);
        ev->xconfigure.y = xw_i16(p + 18);
        ev->xconfigure.width = xw_u16(p + 20);
        ev->xconfigure.height = xw_u16(p + 22);
        ev->xconfigure.border_width = xw_u16(p + 24);
        ev->xconfigure.override_redirect = p[26] ? True : False;
        break;
    case PropertyNotify:
        ev->xproperty.window = (Window)xw_u32(p + 4);
        ev->xproperty.atom = (Atom)xw_u32(p + 8);
        ev->xproperty.time = xw_u32(p + 12);
        ev->xproperty.state = p[16];
        break;
    case FocusIn:
    case FocusOut:
        ev->xfocus.window = (Window)xw_u32(p + 4);
        ev->xfocus.mode = p[8];
        ev->xfocus.detail = p[1];
        break;
    case VisibilityNotify:
        ev->xvisibility.window = (Window)xw_u32(p + 4);
        ev->xvisibility.count = p[8];
        break;
    case SelectionRequest:
        ev->xselectionrequest.time = xw_u32(p + 4);
        ev->xselectionrequest.owner = (Window)xw_u32(p + 8);
        ev->xselectionrequest.requestor = (Window)xw_u32(p + 12);
        ev->xselectionrequest.selection = (Atom)xw_u32(p + 16);
        ev->xselectionrequest.target = (Atom)xw_u32(p + 20);
        ev->xselectionrequest.property = (Atom)xw_u32(p + 24);
        break;
    case SelectionNotify:
        ev->xselection.time = xw_u32(p + 4);
        ev->xselection.requestor = (Window)xw_u32(p + 8);
        ev->xselection.selection = (Atom)xw_u32(p + 12);
        ev->xselection.target = (Atom)xw_u32(p + 16);
        ev->xselection.property = (Atom)xw_u32(p + 20);
        break;
    case SelectionClear:
        ev->xselectionclear.time = xw_u32(p + 4);
        ev->xselectionclear.window = (Window)xw_u32(p + 8);
        ev->xselectionclear.selection = (Atom)xw_u32(p + 12);
        break;
    case ClientMessage:
        ev->xclient.window = (Window)xw_u32(p + 4);
        ev->xclient.message_type = (Atom)xw_u32(p + 8);
        ev->xclient.format = p[1];
        memcpy(ev->xclient.data.b, p + 12, 20U);
        break;
    default:
        break;
    }
}

static int read_event_packet(Display *d, uint8_t pkt[32], int timeout_ms)
{
    for (;;) {
        if (x_read_exact(d->fd, pkt, 32, timeout_ms) < 0)
            return -1;
        if (pkt[0] == 1U) {
            if (reply_discard(d, xw_u32(pkt + 4) * 4U) < 0)
                return -1;
            continue;
        }
        if (pkt[0] == 0U)
            continue;
        return 0;
    }
}

int XPending(Display *display)
{
    if (display == NULL)
        return 0;
    while (display->q.ev_count < X_EV_QUEUE_CAP) {
        struct pollfd pfd;
        uint8_t pkt[32];
        pfd.fd = display->fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        if (poll(&pfd, 1, 0) <= 0)
            return display->q.ev_count;
        if (read_event_packet(display, pkt, 100) < 0)
            return display->q.ev_count;
        push_event(display, pkt);
    }
    return display->q.ev_count;
}

int XNextEvent(Display *display, XEvent *event_return)
{
    uint8_t pkt[32];
    if (display == NULL || event_return == NULL)
        return -1;
    while (display->q.ev_count == 0) {
        if (read_event_packet(display, pkt, 5000) < 0)
            return -1;
        push_event(display, pkt);
    }
    memcpy(pkt, display->q.evq[display->q.ev_head], 32);
    display->q.ev_head = (display->q.ev_head + 1) % X_EV_QUEUE_CAP;
    display->q.ev_count--;
    convert_event(display, pkt, event_return);
    return 0;
}

int XPeekEvent(Display *display, XEvent *event_return)
{
    if (display == NULL || event_return == NULL)
        return -1;
    if (XPending(display) == 0)
        return -1;
    convert_event(display, display->q.evq[display->q.ev_head], event_return);
    return 0;
}

int XFlush(Display *display)
{
    (void)display;
    return 0;
}

int XSync(Display *display, Bool discard)
{
    uint8_t req[4];
    uint8_t rep[32];
    if (display == NULL)
        return -1;
    if (discard) {
        display->q.ev_head = 0;
        display->q.ev_tail = 0;
        display->q.ev_count = 0;
    }
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_GET_INPUT_FOCUS;
    xw_put16(req + 2, 1U);
    return wait_reply(display, send_request(display, req, 4U), rep, sizeof(rep));
}

KeySym XLookupKeysym(XKeyEvent *key_event, int index)
{
    (void)index;
    if (key_event == NULL)
        return 0;
    return (KeySym)x11_keycode_to_keysym((uint8_t)key_event->keycode,
                                         (uint16_t)key_event->state);
}

KeyCode XKeysymToKeycode(Display *display, KeySym keysym)
{
    (void)display;
    return x11_keysym_to_keycode((uint32_t)keysym);
}

KeySym XStringToKeysym(const char *string)
{
    if (string == NULL)
        return 0;
    if (strcmp(string, "Return") == 0) return 0xff0dU;
    if (strcmp(string, "BackSpace") == 0) return 0xff08U;
    if (strcmp(string, "Tab") == 0) return 0xff09U;
    if (strcmp(string, "Escape") == 0) return 0xff1bU;
    if (strcmp(string, "space") == 0) return 0x20U;
    if (strcmp(string, "Right") == 0) return 0xff53U;
    if (strcmp(string, "Left") == 0) return 0xff51U;
    if (strcmp(string, "Up") == 0) return 0xff52U;
    if (strcmp(string, "Down") == 0) return 0xff54U;
    if (string[0] != '\0' && string[1] == '\0')
        return (KeySym)(unsigned char)string[0];
    return 0;
}

int XLookupString(XKeyEvent *event_struct, char *buffer_return,
                  int bytes_buffer, KeySym *keysym_return, void *status_in_out)
{
    KeySym ks;
    (void)status_in_out;
    if (event_struct == NULL)
        return 0;
    ks = XLookupKeysym(event_struct, 0);
    if (keysym_return)
        *keysym_return = ks;
    if (buffer_return != NULL && bytes_buffer > 0)
        return x11_keysym_to_ascii((uint32_t)ks, buffer_return, (uint16_t)event_struct->state);
    return 0;
}

/* ---------- global extension queries ---------- */

Bool XQueryExtension(Display *display, const char *name, int *major_opcode_return,
                     int *first_event_return, int *first_error_return)
{
    uint8_t req[256];
    uint8_t rep[32];
    uint32_t n = name ? (uint32_t)strlen(name) : 0U;
    uint32_t total;
    if (display == NULL || n > 200U)
        return False;
    total = 8U + xw_pad4(n);
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_QUERY_EXTENSION;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    xw_put16(req + 4, (uint16_t)n);
    memcpy(req + 8, name, n);
    if (wait_reply(display, send_request(display, req, total), rep, sizeof(rep)) < 0)
        return False;
    if (major_opcode_return) *major_opcode_return = rep[8];
    if (first_event_return) *first_event_return = rep[9];
    if (first_error_return) *first_error_return = rep[10];
    return rep[1] ? True : False;
}

char **XListExtensions(Display *display, int *nextensions_return)
{
    uint8_t req[4];
    uint8_t rep[32 + 128];
    int n;
    int off = 32;
    char **list;
    if (nextensions_return) *nextensions_return = 0;
    memset(req, 0, sizeof(req));
    req[0] = X11_OP_LIST_EXTENSIONS;
    xw_put16(req + 2, 1U);
    if (wait_reply(display, send_request(display, req, 4U), rep, sizeof(rep)) < 0)
        return NULL;
    n = rep[1];
    list = (char **)calloc((size_t)(n > 0 ? n : 1), sizeof(char *));
    if (list == NULL)
        return NULL;
    for (int i = 0; i < n; i++) {
        uint32_t len = rep[off++];
        list[i] = (char *)malloc(len + 1U);
        if (list[i] != NULL) {
            memcpy(list[i], rep + off, len);
            list[i][len] = '\0';
        }
        off += (int)xw_pad4(len);
    }
    if (nextensions_return) *nextensions_return = n;
    return list;
}

/* ---------- SHAPE extension ---------- */

static void ext_init(Display *d)
{
    if (d->ext.ext_queried)
        return;
    d->ext.ext_queried = 1;
    if (XQueryExtension(d, "SHAPE", &d->ext.shape_op, &d->ext.shape_ev, &d->ext.shape_err)) {
        d->ext.shape_op = d->ext.shape_op ? d->ext.shape_op : X11_EXT_SHAPE_OPCODE;
    }
    if (XQueryExtension(d, "RANDR", &d->ext.randr_op, &d->ext.randr_ev, &d->ext.randr_err)) {
        d->ext.randr_op = d->ext.randr_op ? d->ext.randr_op : X11_EXT_RANDR_OPCODE;
    }
    if (XQueryExtension(d, "RENDER", &d->ext.render_op, &d->ext.render_ev, &d->ext.render_err)) {
        d->ext.render_op = d->ext.render_op ? d->ext.render_op : X11_EXT_RENDER_OPCODE;
    }
}

Bool XShapeQueryExtension(Display *display, int *event_base, int *error_base)
{
    int op = 0;
    int ev = 0;
    int er = 0;
    if (display == NULL)
        return False;
    ext_init(display);
    if (!XQueryExtension(display, "SHAPE", &op, &ev, &er))
        return False;
    display->ext.shape_op = op;
    display->ext.shape_ev = ev;
    display->ext.shape_err = er;
    if (event_base) *event_base = ev;
    if (error_base) *error_base = er;
    return True;
}

Status XShapeQueryVersion(Display *display, int *major_version, int *minor_version)
{
    uint8_t req[4];
    uint8_t rep[32];
    if (display == NULL)
        return 0;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.shape_op ? display->ext.shape_op : X11_EXT_SHAPE_OPCODE);
    req[1] = X11_SHAPE_QUERY_VERSION;
    xw_put16(req + 2, 1U);
    if (wait_reply(display, send_request(display, req, 4U), rep, sizeof(rep)) < 0)
        return 0;
    if (major_version) *major_version = xw_u16(rep + 8);
    if (minor_version) *minor_version = xw_u16(rep + 10);
    return 1;
}

void XShapeCombineRectangles(Display *display, Window dest, int dest_kind, /* NOSONAR: Xlib ABI signature */
                             int x_off, int y_off, XRectangle *rects, int n_rects,
                             int op, int ordering)
{
    uint32_t total = 16U + (uint32_t)n_rects * 8U;
    uint8_t *req = (uint8_t *)malloc(total);
    if (req == NULL || display == NULL)
        return;
    ext_init(display);
    memset(req, 0, total);
    req[0] = (uint8_t)(display->ext.shape_op ? display->ext.shape_op : X11_EXT_SHAPE_OPCODE);
    req[1] = X11_SHAPE_RECTANGLES;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    req[4] = (uint8_t)op;
    req[5] = (uint8_t)dest_kind;
    req[6] = (uint8_t)ordering;
    xw_put32(req + 8, dest);
    xw_put16(req + 12, (uint16_t)(int16_t)x_off);
    xw_put16(req + 14, (uint16_t)(int16_t)y_off);
    for (int i = 0; i < n_rects; i++) {
        xw_put16(req + 16U + (uint32_t)i * 8U + 0, (uint16_t)(int16_t)rects[i].x);
        xw_put16(req + 16U + (uint32_t)i * 8U + 2, (uint16_t)(int16_t)rects[i].y);
        xw_put16(req + 16U + (uint32_t)i * 8U + 4, rects[i].width);
        xw_put16(req + 16U + (uint32_t)i * 8U + 6, rects[i].height);
    }
    send_request(display, req, total);
    free(req);
}

void XShapeCombineMask(Display *display, Window dest, int dest_kind,
                       int x_off, int y_off, Pixmap src, int op)
{
    uint8_t req[24];
    if (display == NULL)
        return;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.shape_op ? display->ext.shape_op : X11_EXT_SHAPE_OPCODE);
    req[1] = X11_SHAPE_MASK;
    xw_put16(req + 2, 5U);
    req[4] = (uint8_t)op;
    req[5] = (uint8_t)dest_kind;
    xw_put32(req + 8, dest);
    xw_put16(req + 12, (uint16_t)(int16_t)x_off);
    xw_put16(req + 14, (uint16_t)(int16_t)y_off);
    xw_put32(req + 20, src);
    send_request(display, req, 24U);
}

void XShapeCombineShape(Display *display, Window dest, int dest_kind, /* NOSONAR: Xlib ABI signature */
                        int x_off, int y_off, Window src, int src_kind, int op)
{
    uint8_t req[24];
    if (display == NULL)
        return;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.shape_op ? display->ext.shape_op : X11_EXT_SHAPE_OPCODE);
    req[1] = X11_SHAPE_COMBINE;
    xw_put16(req + 2, 5U);
    req[4] = (uint8_t)op;
    req[5] = (uint8_t)dest_kind;
    req[6] = (uint8_t)src_kind;
    xw_put32(req + 8, dest);
    xw_put16(req + 12, (uint16_t)(int16_t)x_off);
    xw_put16(req + 14, (uint16_t)(int16_t)y_off);
    xw_put32(req + 20, src);
    send_request(display, req, 24U);
}

void XShapeOffsetShape(Display *display, Window dest, int dest_kind, int x_off, int y_off)
{
    uint8_t req[16];
    if (display == NULL)
        return;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.shape_op ? display->ext.shape_op : X11_EXT_SHAPE_OPCODE);
    req[1] = X11_SHAPE_OFFSET;
    xw_put16(req + 2, 4U);
    req[5] = (uint8_t)dest_kind;
    xw_put32(req + 4, dest);
    xw_put16(req + 8, (uint16_t)(int16_t)x_off);
    xw_put16(req + 10, (uint16_t)(int16_t)y_off);
    send_request(display, req, 16U);
}

Status XShapeQueryExtents(Display *display, Window window, /* NOSONAR: Xlib ABI signature */
                          Bool *bounding_shaped, Bool *clip_shaped,
                          int *bounding_x, int *bounding_y,
                          unsigned int *bounding_width, unsigned int *bounding_height,
                          int *clip_x, int *clip_y,
                          unsigned int *clip_width, unsigned int *clip_height)
{
    uint8_t req[8];
    uint8_t rep[32];
    if (display == NULL)
        return 0;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.shape_op ? display->ext.shape_op : X11_EXT_SHAPE_OPCODE);
    req[1] = X11_SHAPE_QUERY_EXTENTS;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, window);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return 0;
    if (bounding_shaped) *bounding_shaped = rep[8] ? True : False;
    if (clip_shaped) *clip_shaped = rep[9] ? True : False;
    if (bounding_x) *bounding_x = xw_i16(rep + 12);
    if (bounding_y) *bounding_y = xw_i16(rep + 14);
    if (bounding_width) *bounding_width = xw_u16(rep + 16);
    if (bounding_height) *bounding_height = xw_u16(rep + 18);
    if (clip_x) *clip_x = xw_i16(rep + 20);
    if (clip_y) *clip_y = xw_i16(rep + 22);
    if (clip_width) *clip_width = xw_u16(rep + 24);
    if (clip_height) *clip_height = xw_u16(rep + 26);
    return 1;
}

XRectangle *XShapeGetRectangles(Display *display, Window window, int kind,
                                int *count, int *ordering)
{
    uint8_t req[12];
    uint8_t rep[32 + 512];
    int n;
    XRectangle *out;
    if (count) *count = 0;
    if (display == NULL)
        return NULL;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.shape_op ? display->ext.shape_op : X11_EXT_SHAPE_OPCODE);
    req[1] = X11_SHAPE_GET_RECTANGLES;
    xw_put16(req + 2, 3U);
    xw_put32(req + 4, window);
    req[8] = (uint8_t)kind;
    if (wait_reply(display, send_request(display, req, 12U), rep, sizeof(rep)) < 0)
        return NULL;
    n = (int)xw_u32(rep + 8);
    if (ordering) *ordering = rep[1];
    if (count) *count = n;
    if (n <= 0)
        return NULL;
    out = (XRectangle *)malloc((size_t)n * sizeof(XRectangle));
    if (out == NULL)
        return NULL;
    for (int i = 0; i < n; i++) {
        out[i].x = xw_i16(rep + 32U + (uint32_t)i * 8U + 0);
        out[i].y = xw_i16(rep + 32U + (uint32_t)i * 8U + 2);
        out[i].width = xw_u16(rep + 32U + (uint32_t)i * 8U + 4);
        out[i].height = xw_u16(rep + 32U + (uint32_t)i * 8U + 6);
    }
    return out;
}

/* ---------- RANDR extension ---------- */

Bool XRRQueryExtension(Display *display, int *event_base_return, int *error_base_return)
{
    int op = 0;
    int ev = 0;
    int er = 0;
    if (display == NULL)
        return False;
    ext_init(display);
    if (!XQueryExtension(display, "RANDR", &op, &ev, &er))
        return False;
    display->ext.randr_op = op;
    display->ext.randr_ev = ev;
    display->ext.randr_err = er;
    if (event_base_return) *event_base_return = ev;
    if (error_base_return) *error_base_return = er;
    return True;
}

static uint8_t randr_op(Display *d)
{
    ext_init(d);
    return (uint8_t)(d->ext.randr_op ? d->ext.randr_op : X11_EXT_RANDR_OPCODE);
}

Status XRRQueryVersion(Display *display, int *major_version_return, int *minor_version_return)
{
    uint8_t req[12];
    uint8_t rep[32];
    if (display == NULL)
        return 0;
    memset(req, 0, sizeof(req));
    req[0] = randr_op(display);
    req[1] = X11_RANDR_QUERY_VERSION;
    xw_put16(req + 2, 3U);
    xw_put32(req + 4, 1U);
    xw_put32(req + 8, 2U);
    if (wait_reply(display, send_request(display, req, 12U), rep, sizeof(rep)) < 0)
        return 0;
    if (major_version_return) *major_version_return = (int)xw_u32(rep + 8);
    if (minor_version_return) *minor_version_return = (int)xw_u32(rep + 12);
    return 1;
}

XRRScreenConfiguration *XRRGetScreenInfo(Display *display, Window window)
{
    uint8_t req[8];
    uint8_t rep[128];
    XRRScreenConfiguration *cfg;
    int nSizes;
    if (display == NULL)
        return NULL;
    memset(req, 0, sizeof(req));
    req[0] = randr_op(display);
    req[1] = X11_RANDR_GET_SCREEN_INFO;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, window);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return NULL;
    cfg = (XRRScreenConfiguration *)calloc(1, sizeof(XRRScreenConfiguration));
    if (cfg == NULL)
        return NULL;
    cfg->dpy = display;
    cfg->root = (Window)xw_u32(rep + 8);
    cfg->rotation = xw_u16(rep + 24);
    cfg->rate = xw_u16(rep + 26);
    nSizes = xw_u16(rep + 20);
    cfg->current_size = xw_u16(rep + 22);
    cfg->nSizes = nSizes;
    cfg->sizes = (XRRScreenSize *)calloc((size_t)(nSizes > 0 ? nSizes : 1), sizeof(XRRScreenSize));
    if (cfg->sizes != NULL) {
        for (int i = 0; i < nSizes; i++) {
            cfg->sizes[i].width = xw_u16(rep + 32U + (uint32_t)i * 8U + 0);
            cfg->sizes[i].height = xw_u16(rep + 32U + (uint32_t)i * 8U + 2);
            cfg->sizes[i].mwidth = xw_u16(rep + 32U + (uint32_t)i * 8U + 4);
            cfg->sizes[i].mheight = xw_u16(rep + 32U + (uint32_t)i * 8U + 6);
        }
    }
    return cfg;
}

XRRScreenSize *XRRConfigSizes(XRRScreenConfiguration *config, int *nSizes)
{
    if (config == NULL)
        return NULL;
    if (nSizes) *nSizes = config->nSizes;
    return config->sizes;
}

SizeID XRRConfigCurrentConfiguration(XRRScreenConfiguration *config, Rotation *rotation)
{
    if (config == NULL)
        return 0;
    if (rotation) *rotation = config->rotation;
    return config->current_size;
}

int XRRConfigCurrentRate(XRRScreenConfiguration *config)
{
    return config ? config->rate : 0;
}

void XRRFreeScreenConfigInfo(XRRScreenConfiguration *config)
{
    if (config != NULL) {
        if (config->sizes != NULL)
            free(config->sizes);
        free(config);
    }
}

Status XRRSetScreenConfigAndRate(Display *display, XRRScreenConfiguration *config,
                                 Drawable draw, int size_index, Rotation rotation,
                                 int rate, Time timestamp)
{
    uint8_t req[24];
    uint8_t rep[32];
    (void)config;
    if (display == NULL)
        return 0;
    memset(req, 0, sizeof(req));
    req[0] = randr_op(display);
    req[1] = X11_RANDR_SET_SCREEN_CONFIG;
    xw_put16(req + 2, 6U);
    xw_put32(req + 4, draw);
    xw_put32(req + 8, (uint32_t)timestamp);
    xw_put32(req + 12, (uint32_t)timestamp);
    xw_put16(req + 16, (uint16_t)size_index);
    xw_put16(req + 18, (uint16_t)rotation);
    xw_put16(req + 20, (uint16_t)rate);
    if (wait_reply(display, send_request(display, req, 24U), rep, sizeof(rep)) < 0)
        return 1;
    return (Status)rep[1];
}

Status XRRSetScreenConfig(Display *display, XRRScreenConfiguration *config, Drawable draw,
                          int size_index, Rotation rotation, Time timestamp)
{
    int rate = config ? config->rate : 60;
    return XRRSetScreenConfigAndRate(display, config, draw, size_index, rotation, rate, timestamp);
}

XRRScreenSize *XRRSizes(Display *display, int screen_number, int *nsizes)
{
    XRRScreenConfiguration *cfg;
    XRRScreenSize *out = NULL;
    Window root = XRootWindow(display, screen_number);
    cfg = XRRGetScreenInfo(display, root);
    if (cfg == NULL)
        return NULL;
    if (cfg->sizes != NULL) {
        int bytes = cfg->nSizes * (int)sizeof(XRRScreenSize);
        out = (XRRScreenSize *)malloc((size_t)bytes);
        if (out != NULL)
            memcpy(out, cfg->sizes, (size_t)bytes);
    }
    if (nsizes) *nsizes = cfg->nSizes;
    XRRFreeScreenConfigInfo(cfg);
    return out;
}

XRRScreenResources *XRRGetScreenResources(Display *display, Window window)
{
    return XRRGetScreenResourcesCurrent(display, window);
}

XRRScreenResources *XRRGetScreenResourcesCurrent(Display *display, Window window)
{
    uint8_t req[8];
    uint8_t rep[32 + 1024];
    XRRScreenResources *res;
    int nCrtcs;
    int nOutputs;
    int nModes;
    int i;
    int off;
    if (display == NULL)
        return NULL;
    memset(req, 0, sizeof(req));
    req[0] = randr_op(display);
    req[1] = X11_RANDR_GET_SCREEN_RESOURCES_CURRENT;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, window);
    if (wait_reply(display, send_request(display, req, 8U), rep, sizeof(rep)) < 0)
        return NULL;
    res = (XRRScreenResources *)calloc(1, sizeof(XRRScreenResources));
    if (res == NULL)
        return NULL;
    res->timestamp = xw_u32(rep + 8);
    res->configTimestamp = xw_u32(rep + 12);
    nCrtcs = xw_u16(rep + 16);
    nOutputs = xw_u16(rep + 18);
    nModes = xw_u16(rep + 20);
    res->nCrtc = nCrtcs;
    res->nOutput = nOutputs;
    res->nMode = nModes;
    off = 32;
    if (nCrtcs > 0) {
        res->crtcs = (RRCrtc *)malloc((size_t)nCrtcs * sizeof(RRCrtc));
        for (i = 0; i < nCrtcs; i++) {
            res->crtcs[i] = (RRCrtc)xw_u32(rep + off);
            off += 4;
        }
    }
    if (nOutputs > 0) {
        res->outputs = (RROutput *)malloc((size_t)nOutputs * sizeof(RROutput));
        for (i = 0; i < nOutputs; i++) {
            res->outputs[i] = (RROutput)xw_u32(rep + off);
            off += 4;
        }
    }
    if (nModes > 0) {
        res->modes = (XRRModeInfo *)calloc((size_t)nModes, sizeof(XRRModeInfo));
        for (i = 0; i < nModes; i++) {
            XRRModeInfo *m = &res->modes[i];
            m->id = (RRMode)xw_u32(rep + off + 0);
            m->width = xw_u16(rep + off + 4);
            m->height = xw_u16(rep + off + 6);
            m->dotClock = xw_u32(rep + off + 8);
            m->hSyncStart = xw_u16(rep + off + 12);
            m->hSyncEnd = xw_u16(rep + off + 14);
            m->hTotal = xw_u16(rep + off + 16);
            m->vSyncStart = xw_u16(rep + off + 20);
            m->vSyncEnd = xw_u16(rep + off + 22);
            m->vTotal = xw_u16(rep + off + 24);
            m->nameLength = xw_u16(rep + off + 26);
            m->modeFlags = xw_u32(rep + off + 28);
            off += 32;
            (void)m;
        }
    }
    return res;
}

void XRRFreeScreenResources(XRRScreenResources *resources)
{
    if (resources == NULL)
        return;
    if (resources->modes != NULL) {
        for (int i = 0; i < resources->nMode; i++) {
            if (resources->modes[i].name != NULL)
                free(resources->modes[i].name);
        }
        free(resources->modes);
    }
    if (resources->crtcs != NULL)
        free(resources->crtcs);
    if (resources->outputs != NULL)
        free(resources->outputs);
    free(resources);
}

XRRCrtcInfo *XRRGetCrtcInfo(Display *display, XRRScreenResources *resources, RRCrtc crtc)
{
    uint8_t req[12];
    uint8_t rep[32];
    XRRCrtcInfo *info;
    (void)resources;
    if (display == NULL)
        return NULL;
    memset(req, 0, sizeof(req));
    req[0] = randr_op(display);
    req[1] = X11_RANDR_GET_CRTC_INFO;
    xw_put16(req + 2, 3U);
    xw_put32(req + 4, crtc);
    if (wait_reply(display, send_request(display, req, 12U), rep, sizeof(rep)) < 0)
        return NULL;
    info = (XRRCrtcInfo *)calloc(1, sizeof(XRRCrtcInfo));
    if (info == NULL)
        return NULL;
    info->timestamp = xw_u32(rep + 8);
    info->x = xw_i16(rep + 12);
    info->y = xw_i16(rep + 14);
    info->width = xw_u16(rep + 16);
    info->height = xw_u16(rep + 18);
    info->mode = (RRMode)xw_u32(rep + 20);
    info->rotation = xw_u16(rep + 24);
    info->rotations = xw_u16(rep + 26);
    info->nOutput = xw_u16(rep + 28);
    info->nPossibleOutput = xw_u16(rep + 30);
    return info;
}

void XRRFreeCrtcInfo(XRRCrtcInfo *crtc_info)
{
    if (crtc_info != NULL) {
        if (crtc_info->outputs) free(crtc_info->outputs);
        if (crtc_info->possible) free(crtc_info->possible);
        free(crtc_info);
    }
}

Status XRRSetCrtcConfig(Display *display, XRRScreenResources *resources, RRCrtc crtc, /* NOSONAR: Xlib ABI signature */
                        Time timestamp, int x, int y, RRMode mode, Rotation rotation,
                        RROutput *outputs, int noutputs)
{
    uint8_t req[64];
    uint8_t rep[32];
    uint32_t total = 32U + (uint32_t)noutputs * 4U;
    (void)resources;
    if (display == NULL)
        return 0;
    memset(req, 0, sizeof(req));
    req[0] = randr_op(display);
    req[1] = X11_RANDR_SET_CRTC_CONFIG;
    xw_put16(req + 2, (uint16_t)(total / 4U));
    xw_put32(req + 4, crtc);
    xw_put32(req + 8, (uint32_t)timestamp);
    xw_put32(req + 12, (uint32_t)timestamp);
    xw_put16(req + 16, (uint16_t)(int16_t)x);
    xw_put16(req + 18, (uint16_t)(int16_t)y);
    xw_put32(req + 20, (uint32_t)mode);
    xw_put16(req + 24, (uint16_t)rotation);
    xw_put16(req + 28, (uint16_t)noutputs);
    for (int i = 0; i < noutputs; i++)
        xw_put32(req + 32U + (uint32_t)i * 4U, (uint32_t)outputs[i]);
    if (wait_reply(display, send_request(display, req, total), rep, sizeof(rep)) < 0)
        return 1;
    return (Status)rep[1];
}

/* ---------- RENDER extension ---------- */

Bool XRenderQueryExtension(Display *display, int *event_base, int *error_base)
{
    int op = 0;
    int ev = 0;
    int er = 0;
    if (display == NULL)
        return False;
    ext_init(display);
    if (!XQueryExtension(display, "RENDER", &op, &ev, &er))
        return False;
    display->ext.render_op = op;
    display->ext.render_ev = ev;
    display->ext.render_err = er;
    if (event_base) *event_base = ev;
    if (error_base) *error_base = er;
    return True;
}

Status XRenderQueryVersion(Display *display, int *major, int *minor)
{
    uint8_t req[12];
    uint8_t rep[32];
    if (display == NULL)
        return 0;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.render_op ? display->ext.render_op : X11_EXT_RENDER_OPCODE);
    req[1] = X11_RENDER_QUERY_VERSION;
    xw_put16(req + 2, 3U);
    xw_put32(req + 4, 0U);
    xw_put32(req + 8, 11U);
    if (wait_reply(display, send_request(display, req, 12U), rep, sizeof(rep)) < 0)
        return 0;
    if (major) *major = (int)xw_u32(rep + 8);
    if (minor) *minor = (int)xw_u32(rep + 12);
    return 1;
}

XRenderPictFormat *XRenderFindVisualFormat(Display *display, Visual *visual)
{
    (void)display;
    (void)visual;
    return NULL;
}

XRenderPictFormat *XRenderFindStandardFormat(Display *display, int format)
{
    static XRenderPictFormat f;
    (void)display;
    (void)format;
    f.id = 1U;
    f.type = 1;
    f.depth = 32;
    return &f;
}

Picture XRenderCreatePicture(Display *display, Drawable drawable, XRenderPictFormat *format,
                             unsigned long valuemask, XRenderPictureAttributes *attributes)
{
    uint8_t req[20];
    uint32_t pid;
    (void)valuemask;
    (void)attributes;
    if (display == NULL)
        return None;
    ext_init(display);
    pid = x_alloc_id(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.render_op ? display->ext.render_op : X11_EXT_RENDER_OPCODE);
    req[1] = X11_RENDER_CREATE_PICTURE;
    xw_put16(req + 2, 5U);
    xw_put32(req + 4, pid);
    xw_put32(req + 8, drawable);
    xw_put32(req + 12, format ? format->id : 1U);
    xw_put32(req + 16, 0U);
    send_request(display, req, 20U);
    return pid;
}

void XRenderFreePicture(Display *display, Picture picture)
{
    uint8_t req[8];
    if (display == NULL)
        return;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.render_op ? display->ext.render_op : X11_EXT_RENDER_OPCODE);
    req[1] = X11_RENDER_FREE_PICTURE;
    xw_put16(req + 2, 2U);
    xw_put32(req + 4, picture);
    send_request(display, req, 8U);
}

Picture XRenderCreateSolidFill(Display *display, const XRenderColor *color)
{
    uint8_t req[16];
    uint32_t pid;
    if (display == NULL)
        return None;
    ext_init(display);
    pid = x_alloc_id(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.render_op ? display->ext.render_op : X11_EXT_RENDER_OPCODE);
    req[1] = 33U;
    xw_put16(req + 2, 4U);
    xw_put32(req + 4, pid);
    xw_put16(req + 8, color->red);
    xw_put16(req + 10, color->green);
    xw_put16(req + 12, color->blue);
    xw_put16(req + 14, color->alpha);
    send_request(display, req, 16U);
    return pid;
}

void XRenderFillRectangle(Display *display, int op, Picture dst, const XRenderColor *color, /* NOSONAR: Xlib ABI signature */
                          int x, int y, unsigned int width, unsigned int height)
{
    uint8_t req[28];
    if (display == NULL)
        return;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.render_op ? display->ext.render_op : X11_EXT_RENDER_OPCODE);
    req[1] = X11_RENDER_FILL_RECTANGLES;
    xw_put16(req + 2, 7U);
    req[4] = (uint8_t)op;
    xw_put32(req + 8, dst);
    xw_put16(req + 12, color->red);
    xw_put16(req + 14, color->green);
    xw_put16(req + 16, color->blue);
    xw_put16(req + 18, color->alpha);
    xw_put16(req + 20, (uint16_t)(int16_t)x);
    xw_put16(req + 22, (uint16_t)(int16_t)y);
    xw_put16(req + 24, (uint16_t)width);
    xw_put16(req + 26, (uint16_t)height);
    send_request(display, req, 28U);
}

void XRenderComposite(Display *display, int op, Picture src, Picture mask, Picture dst, /* NOSONAR: Xlib ABI signature */
                      int src_x, int src_y, int mask_x, int mask_y,
                      int dst_x, int dst_y, unsigned int width, unsigned int height)
{
    uint8_t req[36];
    if (display == NULL)
        return;
    ext_init(display);
    memset(req, 0, sizeof(req));
    req[0] = (uint8_t)(display->ext.render_op ? display->ext.render_op : X11_EXT_RENDER_OPCODE);
    req[1] = X11_RENDER_COMPOSITE;
    xw_put16(req + 2, 9U);
    req[4] = (uint8_t)op;
    xw_put32(req + 8, src);
    xw_put32(req + 12, mask);
    xw_put32(req + 16, dst);
    xw_put16(req + 20, (uint16_t)(int16_t)src_x);
    xw_put16(req + 22, (uint16_t)(int16_t)src_y);
    xw_put16(req + 24, (uint16_t)(int16_t)mask_x);
    xw_put16(req + 26, (uint16_t)(int16_t)mask_y);
    xw_put16(req + 28, (uint16_t)(int16_t)dst_x);
    xw_put16(req + 30, (uint16_t)(int16_t)dst_y);
    xw_put16(req + 32, (uint16_t)width);
    xw_put16(req + 34, (uint16_t)height);
    send_request(display, req, 36U);
}
