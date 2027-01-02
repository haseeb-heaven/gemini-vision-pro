/* ReUnix project code; not part of original Research Unix V7.
 * ReUnix X11 display server (/usr/bin/Xorg): a C11 implementation of the X11
 * wire protocol over /dev/fb0, /dev/mouse and /dev/kbd with AF_UNIX transport
 * (/usr/reunix-x11.sock), core atoms/properties, selections and cut buffers, and the
 * SHAPE, RANDR and RENDER extension subsets. */

#include "x11_internal.h"
#include <signal.h>

/* ---------- atoms ---------- */

struct x11_atom_entry {
    uint32_t id;
    char name[32];
};

static struct x11_atom_entry atoms[X11_MAX_ATOMS];
static int atom_count = 0;
static int atoms_initialised = 0;
static uint32_t next_atom_id = 1U;

static const char *const predefined_atom_names[] = {
    "PRIMARY", "SECONDARY", "ARC", "ATOM", "BITMAP", "CARDINAL", "COLORMAP",
    "CURSOR", "CUT_BUFFER0", "CUT_BUFFER1", "CUT_BUFFER2", "CUT_BUFFER3",
    "CUT_BUFFER4", "CUT_BUFFER5", "CUT_BUFFER6", "CUT_BUFFER7", "DRAWABLE",
    "FONT", "INTEGER", "PIXMAP", "POINT", "RECTANGLE", "RESOURCE_MANAGER",
    "RGB_COLOR_MAP", "RGB_BEST_MAP", "RGB_BLUE_MAP", "RGB_DEFAULT_MAP",
    "RGB_GRAY_MAP", "RGB_GREEN_MAP", "RGB_RED_MAP", "STRING", "VISUALID",
    "WINDOW", "WM_COMMAND", "WM_HINTS", "WM_CLIENT_MACHINE", "WM_ICON_NAME",
    "WM_ICON_SIZE", "WM_NAME", "WM_NORMAL_HINTS", "WM_SIZE_HINTS",
    "WM_ZOOM_HINTS", "MIN_SPACE", "NORM_SPACE", "MAX_SPACE", "END_SPACE",
    "SUPERSCRIPT_X", "SUPERSCRIPT_Y", "SUBSCRIPT_X", "SUBSCRIPT_Y",
    "UNDERLINE_POSITION", "UNDERLINE_THICKNESS", "STRIKEOUT_ASCENT",
    "STRIKEOUT_DESCENT", "ITALIC_ANGLE", "X_HEIGHT", "QUAD_WIDTH", "WEIGHT",
    "POINT_SIZE", "RESOLUTION", "COPYRIGHT", "NOTICE"
};

static void atoms_init(void)
{
    if (atoms_initialised)
        return;
    atoms_initialised = 1;
    atom_count = 0;
    for (int i = 0; i < (int)(sizeof(predefined_atom_names) / sizeof(predefined_atom_names[0])); i++) {
        atoms[atom_count].id = (uint32_t)(i + 1);
        strncpy(atoms[atom_count].name, predefined_atom_names[i], sizeof(atoms[atom_count].name) - 1U);
        atoms[atom_count].name[sizeof(atoms[atom_count].name) - 1U] = '\0';
        atom_count++;
    }
    next_atom_id = (uint32_t)atom_count + 1U;
}

uint32_t x11_atom_intern(const char *name, int only_if_exists)
{
    char clean[32];
    size_t n;
    if (name == NULL)
        return 0U;
    atoms_init();
    for (int i = 0; i < atom_count; i++) {
        if (strcmp(atoms[i].name, name) == 0)
            return atoms[i].id;
    }
    if (only_if_exists)
        return 0U;
    if (atom_count >= X11_MAX_ATOMS)
        return 0U;
    n = strlen(name);
    if (n >= sizeof(clean))
        n = sizeof(clean) - 1U;
    memcpy(clean, name, n);
    clean[n] = '\0';
    atoms[atom_count].id = next_atom_id++;
    strncpy(atoms[atom_count].name, clean, sizeof(atoms[atom_count].name) - 1U);
    atoms[atom_count].name[sizeof(atoms[atom_count].name) - 1U] = '\0';
    atom_count++;
    return atoms[atom_count - 1].id;
}

const char *x11_atom_name(uint32_t atom)
{
    atoms_init();
    for (int i = 0; i < atom_count; i++) {
        if (atoms[i].id == atom)
            return atoms[i].name;
    }
    return NULL;
}

/* ---------- reply plumbing ---------- */

#define X11_EAGAIN 11
#define X11_MAX_OUTBUF (18U * 1024U * 1024U)

static int server_sock_try_send(int fd, const void *buf, uint32_t len)
{
    struct v7_sock_req req;
    memset(&req, 0, sizeof(req));
    req.op = V7_SOCKOP_SEND;
    req.a0 = fd;
    req.a1 = (int32_t)len;
    req.buf = (void *)buf; /* NOSONAR: kernel socket ABI takes void* */
    return v7_socketcall(&req);
}

static void server_sock_set_nonblock(int fd)
{
    struct v7_sock_req req;
    memset(&req, 0, sizeof(req));
    req.op = V7_SOCKOP_NONBLOCK;
    req.a0 = fd;
    req.a1 = 1;
    (void)v7_socketcall(&req);
}

static void client_queue_append(int client, const uint8_t *data, uint32_t len)
{
    struct x11_client *cl = &x11_clients[client];
    uint32_t need = cl->outlen + len;
    if (cl->out_overflow)
        return;
    if (need > X11_MAX_OUTBUF) {
        cl->out_overflow = 1;
        return;
    }
    if (need > cl->outcap) {
        uint32_t cap = cl->outcap ? cl->outcap : 256U;
        uint8_t *nb;
        while (cap < need)
            cap *= 2U;
        nb = (uint8_t *)realloc(cl->outbuf, cap);
        if (nb == NULL) {
            x11_drop_client(client);
            return;
        }
        cl->outbuf = nb;
        cl->outcap = cap;
    }
    memcpy(cl->outbuf + cl->outlen, data, len);
    cl->outlen += len;
}

static void client_flush(int client)
{
    struct x11_client *cl;
    if (client < 0 || client >= X11_MAX_CLIENTS || !x11_clients[client].used)
        return;
    cl = &x11_clients[client];
    while (cl->outlen > 0U) {
        int n = server_sock_try_send(cl->fd, cl->outbuf, cl->outlen);
        if (n <= 0)
            break;
        if ((uint32_t)n >= cl->outlen) {
            cl->outlen = 0U;
            break;
        }
        memmove(cl->outbuf, cl->outbuf + n, cl->outlen - (uint32_t)n);
        cl->outlen -= (uint32_t)n;
    }
}

void x11_client_write(int client, const uint8_t *data, uint32_t len)
{
    struct x11_client *cl;
    int n;
    uint32_t sent = 0;
    if (client < 0 || client >= X11_MAX_CLIENTS || !x11_clients[client].used)
        return;
    cl = &x11_clients[client];
    if (cl->outlen == 0U) {
        n = server_sock_try_send(cl->fd, data, len);
        if (n > 0)
            sent = (uint32_t)n;
    }
    if (sent < len)
        client_queue_append(client, data + sent, len - sent);
}

static void emit_to_client(int client, const uint8_t ev[32])
{
    uint8_t out[32];
    if (client < 0 || client >= X11_MAX_CLIENTS || !x11_clients[client].used)
        return;
    memcpy(out, ev, 32);
    xw_put16(out + 2, (uint16_t)x11_clients[client].seq);
    x11_client_write(client, out, 32U);
}

void x11_send_reply_raw(int client, const uint8_t *buf)
{
    uint8_t out[32];
    if (client < 0 || client >= X11_MAX_CLIENTS || !x11_clients[client].used)
        return;
    memcpy(out, buf, 32);
    xw_put16(out + 2, (uint16_t)x11_clients[client].seq);
    x11_client_write(client, out, 32U);
}

void x11_send_reply(int client, const uint8_t *buf, uint32_t len)
{
    uint8_t tmp[4096];
    if (client < 0 || client >= X11_MAX_CLIENTS || !x11_clients[client].used)
        return;
    if (len > sizeof(tmp)) {
        /* Large replies are written in two parts to avoid a big stack copy. */
        uint8_t hdr[32];
        memcpy(hdr, buf, 32);
        xw_put16(hdr + 2, (uint16_t)x11_clients[client].seq);
        x11_client_write(client, hdr, 32U);
        x11_client_write(client, buf + 32, len - 32U);
        return;
    }
    for (int i = 0; i < len; i++)
        tmp[i] = buf[i];
    if (len >= 4U)
        xw_put16(tmp + 2, (uint16_t)x11_clients[client].seq);
    x11_client_write(client, tmp, len);
}

/* ---------- properties ---------- */

struct x11_prop *x11_find_prop(uint32_t win_id, uint32_t atom)
{
    struct x11_window *w = x11_window_at(win_id);
    if (w == NULL || atom == 0U)
        return NULL;
    for (int i = 0; i < X11_MAX_PROPS; i++) {
        if (w->props[i].used && w->props[i].atom == atom)
            return &w->props[i];
    }
    return NULL;
}

static void property_notify(uint32_t win_id, uint32_t atom, int deleted)
{
    uint8_t ev[32];
    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_PROPERTY_NOTIFY;
    xw_put32(ev + 4, win_id);
    xw_put32(ev + 8, atom);
    xw_put32(ev + 12, x11_time_now * 1000U);
    ev[16] = deleted ? 1U : 0U;
    x11_emit_event(win_id, ev, X11_MASK_PROPERTY_CHANGE);
}

int x11_set_property(const struct x11_prop_set *ps)
{
    uint32_t win_id = ps->win_id;
    uint32_t atom = ps->atom;
    uint32_t type = ps->type;
    uint8_t format = ps->format;
    uint32_t nbytes = ps->nbytes;
    const uint8_t *data = ps->data;
    int mode = ps->mode;
    int notify = ps->notify;
    struct x11_window *w = x11_window_at(win_id);
    struct x11_prop *p;
    uint8_t *copy;

    if (w == NULL || atom == 0U)
        return -1;
    if (format != 8U && format != 16U && format != 32U)
        return -1;
    if (nbytes == 0U) {
        if (x11_find_prop(win_id, atom) != NULL)
            return x11_delete_property(win_id, atom, notify);
        if (notify)
            property_notify(win_id, atom, 0);
        return 0;
    }
    p = x11_find_prop(win_id, atom);
    if (p == NULL) {
        for (int i = 0; i < X11_MAX_PROPS; i++) {
            if (!w->props[i].used) {
                p = &w->props[i];
                break;
            }
        }
        if (p == NULL)
            return -1;
        p->used = 1;
        p->atom = atom;
        p->type = type;
        p->format = format;
        p->nbytes = 0U;
        p->data = NULL;
    }
    copy = (uint8_t *)malloc(nbytes);
    if (copy == NULL)
        return -1;
    memcpy(copy, data, nbytes);
    if (mode == 0 || p->data == NULL) {
        if (p->data != NULL)
            free(p->data);
        p->data = copy;
        p->nbytes = nbytes;
        p->type = type;
        p->format = format;
    } else if (mode == 1) { /* Prepend */
        uint8_t *jo = (uint8_t *)malloc(nbytes + p->nbytes);
        if (jo == NULL) { free(copy); return -1; }
        memcpy(jo, copy, nbytes);
        memcpy(jo + nbytes, p->data, p->nbytes);
        free(copy);
        free(p->data);
        p->data = jo;
        p->nbytes += nbytes;
    } else { /* Append */
        uint8_t *jo = (uint8_t *)malloc(nbytes + p->nbytes);
        if (jo == NULL) { free(copy); return -1; }
        memcpy(jo, p->data, p->nbytes);
        memcpy(jo + p->nbytes, copy, nbytes);
        free(copy);
        free(p->data);
        p->data = jo;
        p->nbytes += nbytes;
    }
    if (notify)
        property_notify(win_id, atom, 0);
    x11_mark_dirty();
    return 0;
}

int x11_delete_property(uint32_t win_id, uint32_t atom, int notify)
{
    struct x11_prop *p = x11_find_prop(win_id, atom);
    if (p == NULL)
        return 0;
    if (p->data != NULL)
        free(p->data);
    p->data = NULL;
    p->used = 0;
    if (notify)
        property_notify(win_id, atom, 1);
    x11_mark_dirty();
    return 0;
}

uint32_t x11_window_title(const struct x11_window *w, char *buf, uint32_t cap)
{
    struct x11_prop *p;
    uint32_t n;
    uint32_t o = 0;
    if (cap == 0U)
        return 0U;
    if (w == NULL) {
        strncpy(buf, "ReUnix", cap - 1U);
        buf[cap - 1U] = '\0';
        return (uint32_t)strlen(buf);
    }
    p = x11_find_prop(w->id, 39U); /* WM_NAME */
    if (p == NULL || p->format != 8U || p->data == NULL)
        p = x11_find_prop(w->id, x11_atom_intern("_NET_WM_NAME", 1));
    if (p != NULL && p->format == 8U && p->data != NULL) {
        n = p->nbytes;
        for (int i = 0; i < n && o + 1U < cap && p->data[i] != '\0'; i++) {
            uint8_t ch = p->data[i];
            if (ch < 32U || ch > 126U)
                ch = ' ';
            buf[o++] = (char)ch;
        }
    }
    if (o == 0U) {
        strncpy(buf, "Window", cap - 1U);
        buf[cap - 1U] = '\0';
        return (uint32_t)strlen(buf);
    }
    buf[o] = '\0';
    return o;
}

/* ---------- selections ---------- */

static struct x11_selection *selection_slot(uint32_t selection, int create)
{
    int i;
    for (i = 0; i < X11_MAX_SELECTIONS; i++) {
        if (x11_selections[i].used && x11_selections[i].selection == selection)
            return &x11_selections[i];
    }
    if (!create)
        return NULL;
    for (i = 0; i < X11_MAX_SELECTIONS; i++) {
        if (!x11_selections[i].used) {
            x11_selections[i].used = 1;
            x11_selections[i].selection = selection;
            x11_selections[i].owner = 0U;
            x11_selections[i].owner_client = -1;
            return &x11_selections[i];
        }
    }
    return NULL;
}

void x11_selection_set_owner(uint32_t selection, uint32_t owner)
{
    struct x11_selection *s = selection_slot(selection, 1);
    int new_client = -1;
    struct x11_window *ow;
    if (s == NULL)
        return;
    ow = x11_window_at(owner);
    if (ow != NULL)
        new_client = ow->client;
    if (s->owner != 0U && s->owner != owner && s->owner_client >= 0) {
        uint8_t ev[32];
        memset(ev, 0, sizeof(ev));
        ev[0] = X11_EV_SELECTION_CLEAR;
        xw_put32(ev + 4, x11_time_now * 1000U);
        xw_put32(ev + 8, s->owner);
        xw_put32(ev + 12, selection);
        emit_to_client(s->owner_client, ev);
    }
    s->owner = owner;
    s->owner_client = new_client;
}

uint32_t x11_selection_owner(uint32_t selection)
{
    struct x11_selection *s = selection_slot(selection, 0);
    return s != NULL ? s->owner : 0U;
}

static void emit_selection_notify(uint32_t requestor, uint32_t selection,
                                  uint32_t target, uint32_t property)
{
    struct x11_window *rw = x11_window_at(requestor);
    uint8_t ev[32];
    if (rw == NULL || rw->client < 0)
        return;
    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_SELECTION_NOTIFY;
    xw_put32(ev + 4, x11_time_now * 1000U);
    xw_put32(ev + 8, requestor);
    xw_put32(ev + 12, selection);
    xw_put32(ev + 16, target);
    xw_put32(ev + 20, property);
    emit_to_client(rw->client, ev);
}

void x11_selection_convert(uint32_t requestor, uint32_t selection, uint32_t target,
                           uint32_t property, uint32_t time)
{
    struct x11_selection *s = selection_slot(selection, 0);
    struct x11_window *ow;
    (void)time;

    if (s != NULL && s->owner != 0U) {
        ow = x11_window_at(s->owner);
        if (ow != NULL && ow->client >= 0) {
            uint8_t ev[32];
            memset(ev, 0, sizeof(ev));
            ev[0] = X11_EV_SELECTION_REQUEST;
            xw_put32(ev + 4, x11_time_now * 1000U);
            xw_put32(ev + 8, s->owner);
            xw_put32(ev + 12, requestor);
            xw_put32(ev + 16, selection);
            xw_put32(ev + 20, target);
            xw_put32(ev + 24, property);
            emit_to_client(ow->client, ev);
            return;
        }
    }
    /* No owner: server-side cut-buffer convenience (ICCCM cut buffers). */
    {
        struct x11_prop *rp = x11_find_prop(X11_ROOT_WINDOW, selection);
        if (rp != NULL && rp->data != NULL && property != 0U) {
            struct x11_prop_set cps;
            cps.win_id = requestor;
            cps.atom = property;
            cps.type = rp->type;
            cps.format = rp->format;
            cps.nbytes = rp->nbytes;
            cps.data = rp->data;
            cps.mode = 0;
            cps.notify = 0;
            x11_set_property(&cps);
            emit_selection_notify(requestor, selection, target, property);
            return;
        }
    }
    emit_selection_notify(requestor, selection, target, 0U);
}

/* ---------- client lifecycle ---------- */

static void send_setup_failure(int client, const char *reason)
{
    uint8_t buf[256];
    uint32_t rl = (uint32_t)strlen(reason);
    uint32_t total = 8U + xw_pad4(rl);
    memset(buf, 0, sizeof(buf));
    buf[0] = 0;
    buf[1] = (uint8_t)rl;
    xw_put16(buf + 2, (uint16_t)(11U));
    xw_put16(buf + 4, 0U);
    xw_put16(buf + 6, (uint16_t)((total - 8U) / 4U));
    memcpy(buf + 8, reason, rl);
    x11_client_write(client, buf, total);
}

static void send_setup_success(int client)
{
    uint8_t buf[512];
    uint32_t off = 40U;
    uint32_t vendor_len = (uint32_t)strlen(X11_VENDOR);
    uint32_t mm_w = (x11_screen_width * 25U) / 96U;
    uint32_t mm_h = (x11_screen_height * 25U) / 96U;

    memset(buf, 0, sizeof(buf));
    buf[0] = 1U;
    buf[1] = 0U;
    xw_put16(buf + 2, X11_PROTO_MAJOR);
    xw_put16(buf + 4, X11_PROTO_MINOR);
    xw_put32(buf + 8, X11_RELEASE);
    xw_put32(buf + 12, x11_clients[client].resource_base);
    xw_put32(buf + 16, x11_clients[client].resource_mask);
    xw_put32(buf + 20, 0U);
    xw_put16(buf + 24, (uint16_t)vendor_len);
    xw_put16(buf + 26, (uint16_t)(X11_MAX_REQUEST_BYTES / 4U));
    buf[28] = 1U;  /* screens */
    buf[29] = 1U;  /* pixmap formats */
    buf[30] = 0U;  /* image byte order: LSB first */
    buf[31] = 32U; /* bitmap scanline unit */
    buf[32] = 32U; /* bitmap scanline pad */
    buf[33] = 8U;  /* min keycode */
    buf[34] = 255U;/* max keycode */
    buf[35] = 0U;

    memcpy(buf + off, X11_VENDOR, vendor_len);
    off += xw_pad4(vendor_len);

    /* pixmap format: depth, bpp, scanline pad + 5 pad */
    buf[off + 0] = 24U;
    buf[off + 1] = 32U;
    buf[off + 2] = 32U;
    off += 8U;

    /* screen */
    xw_put32(buf + off + 0, X11_ROOT_WINDOW);
    xw_put32(buf + off + 4, X11_DEFAULT_COLORMAP);
    xw_put32(buf + off + 8, 0x00ffffffU);
    xw_put32(buf + off + 12, 0x00000000U);
    xw_put32(buf + off + 16, 0U);
    xw_put16(buf + off + 20, (uint16_t)x11_screen_width);
    xw_put16(buf + off + 22, (uint16_t)x11_screen_height);
    xw_put16(buf + off + 24, (uint16_t)mm_w);
    xw_put16(buf + off + 26, (uint16_t)mm_h);
    xw_put16(buf + off + 28, 1U);
    xw_put16(buf + off + 30, 1U);
    xw_put32(buf + off + 32, X11_ROOT_VISUAL);
    buf[off + 36] = 0U;  /* backing stores */
    buf[off + 37] = 0U;  /* save unders */
    buf[off + 38] = 24U; /* root depth */
    buf[off + 39] = 1U;  /* number of allowed depths */
    buf[off + 40] = 24U; /* depth */
    buf[off + 41] = 0U;
    xw_put16(buf + off + 42, 1U); /* visuals */
    xw_put32(buf + off + 44, 0U);
    xw_put32(buf + off + 48, X11_ROOT_VISUAL);
    buf[off + 52] = 4U;  /* TrueColor */
    buf[off + 53] = 8U;  /* bits per rgb */
    xw_put16(buf + off + 54, 256U);
    xw_put32(buf + off + 56, 0x00ff0000U);
    xw_put32(buf + off + 60, 0x0000ff00U);
    xw_put32(buf + off + 64, 0x000000ffU);
    xw_put32(buf + off + 68, 0U);
    off += 72U;

    xw_put16(buf + 6, (uint16_t)((off - 40U) / 4U));
    x11_client_write(client, buf, off);
}

void x11_drop_client(int client)
{
    int i;
    if (client < 0 || client >= X11_MAX_CLIENTS || !x11_clients[client].used)
        return;
    x11_destroy_client_resources(client);
    if (x11_clients[client].fd >= 0)
        v7_close(x11_clients[client].fd);
    if (x11_clients[client].inbuf != NULL)
        free(x11_clients[client].inbuf);
    if (x11_clients[client].outbuf != NULL)
        free(x11_clients[client].outbuf);
    memset(&x11_clients[client], 0, sizeof(x11_clients[client]));
    x11_clients[client].fd = -1;
    (void)i;
}

static int find_or_alloc_pixmap(uint32_t id, int client)
{
    int i;
    for (i = 0; i < X11_MAX_PIXMAPS; i++) {
        if (x11_pixmaps[i].used && x11_pixmaps[i].id == id)
            return -1;
    }
    for (i = 0; i < X11_MAX_PIXMAPS; i++) {
        if (!x11_pixmaps[i].used) {
            (void)client;
            return i;
        }
    }
    return -1;
}

static int find_or_alloc_gc(uint32_t id, int client)
{
    int i;
    for (i = 0; i < X11_MAX_GCS; i++) {
        if (x11_gcs[i].used && x11_gcs[i].id == id)
            return -1;
    }
    for (i = 0; i < X11_MAX_GCS; i++) {
        if (!x11_gcs[i].used) {
            (void)client;
            return i;
        }
    }
    return -1;
}

/* ---------- drawing helpers ---------- */

static void gc_apply_defaults(struct x11_gc *gc)
{
    gc->foreground = 0xff000000U;
    gc->background = 0xffffffffU;
    gc->plane_mask = 0xffffffffU;
    gc->function = 3U; /* GXcopy */
    gc->font = 0U;
    gc->line_width = 1;
}

static void gc_parse_values(struct x11_gc *gc, uint32_t mask, const uint8_t *v)
{
    uint32_t off = 0;
#define GET32(field) do { gc->field = xw_u32(v + off); off += 4; } while (0)
    if (mask & X11_GC_FUNCTION) GET32(function);
    if (mask & X11_GC_PLANE_MASK) GET32(plane_mask);
    if (mask & X11_GC_FOREGROUND) GET32(foreground);
    if (mask & X11_GC_BACKGROUND) GET32(background);
    if (mask & X11_GC_LINE_WIDTH) GET32(line_width);
    if (mask & X11_GC_LINE_STYLE) off += 4;
    if (mask & X11_GC_CAP_STYLE) off += 4;
    if (mask & X11_GC_JOIN_STYLE) off += 4;
    if (mask & X11_GC_FILL_STYLE) off += 4;
    if (mask & X11_GC_FILL_RULE) off += 4;
    if (mask & X11_GC_TILE) off += 4;
    if (mask & X11_GC_STIPPLE) off += 4;
    if (mask & X11_GC_TILE_STIPPLE_X) off += 4;
    if (mask & X11_GC_TILE_STIPPLE_Y) off += 4;
    if (mask & X11_GC_FONT) GET32(font);
    if (mask & X11_GC_SUBWINDOW_MODE) off += 4;
    if (mask & X11_GC_GRAPHICS_EXPOSURES) off += 4;
    if (mask & X11_GC_CLIP_X) off += 4;
    if (mask & X11_GC_CLIP_Y) off += 4;
    if (mask & X11_GC_CLIP_MASK) off += 4;
#undef GET32
}


/* ---------- extension handlers ---------- */

static void shape_get_rects_list(struct x11_window *w, uint8_t kind,
                                 struct x11_rect *out, int *count)
{
    int i;
    *count = 0;
    if (w == NULL)
        return;
    if (kind == X11_SHAPE_BOUNDING) {
        for (i = 0; i < w->n_shape_bounding; i++)
            out[(*count)++] = w->shape_bounding[i];
    } else if (kind == X11_SHAPE_CLIP) {
        for (i = 0; i < w->n_shape_clip; i++)
            out[(*count)++] = w->shape_clip[i];
    } else if (kind == X11_SHAPE_INPUT) {
        for (i = 0; i < w->n_shape_input; i++)
            out[(*count)++] = w->shape_input[i];
    }
}

static void shape_store_rects(struct x11_window *w, uint8_t kind, uint8_t op,
                              struct x11_rect *rects, int n)
{
    struct x11_rect *dst;
    int *dst_n;
    int i;
    if (w == NULL)
        return;
    if (kind == X11_SHAPE_BOUNDING) {
        dst = w->shape_bounding;
        dst_n = &w->n_shape_bounding;
    } else if (kind == X11_SHAPE_CLIP) {
        dst = w->shape_clip;
        dst_n = &w->n_shape_clip;
    } else {
        dst = w->shape_input;
        dst_n = &w->n_shape_input;
    }
    if (op == X11_SHAPE_SET) {
        *dst_n = 0;
        for (i = 0; i < n && *dst_n < X11_MAX_SHAPE_RECTS; i++)
            dst[(*dst_n)++] = rects[i];
    } else if (op == X11_SHAPE_UNION) {
        for (i = 0; i < n && *dst_n < X11_MAX_SHAPE_RECTS; i++)
            dst[(*dst_n)++] = rects[i];
    } else if (op == X11_SHAPE_INTERSECT) {
        for (i = 0; i < n && i < *dst_n; i++)
            dst[i] = rects[i];
        *dst_n = n < *dst_n ? n : *dst_n;
    } else if (op == X11_SHAPE_SUBTRACT) {
        *dst_n = 0;
    } else { /* invert */
        *dst_n = 0;
    }
}

static void shape_reply_version(int c)
{
    uint8_t rep[64];
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    xw_put16(rep + 8, 1U);
    xw_put16(rep + 10, 1U);
    x11_send_reply_raw(c, rep);
}

static void shape_handle_rectangles(int c, const uint8_t *req, uint32_t len)
{
    uint8_t op = req[4];
    uint8_t kind = req[5];
    struct x11_window *w = x11_window_at(xw_u32(req + 8));
    int16_t xo = xw_i16(req + 12);
    int16_t yo = xw_i16(req + 14);
    int count = (int)((len - 16U) / 8U);
    struct x11_rect rects[X11_MAX_SHAPE_RECTS];
    int n = count < X11_MAX_SHAPE_RECTS ? count : X11_MAX_SHAPE_RECTS;
    for (int i = 0; i < n; i++) {
        rects[i].x = (int16_t)(xw_i16(req + 16U + (uint32_t)i * 8U) + xo);
        rects[i].y = (int16_t)(xw_i16(req + 18U + (uint32_t)i * 8U) + yo);
        rects[i].w = xw_u16(req + 20U + (uint32_t)i * 8U);
        rects[i].h = xw_u16(req + 22U + (uint32_t)i * 8U);
    }
    shape_store_rects(w, kind, op, rects, n);
    x11_mark_dirty();
    (void)c;
}

static int shape_bbox_from_pixmap(const struct x11_pixmap *pm, int16_t xo, int16_t yo,
                                  struct x11_rect *rects)
{
    int minx = 0;
    int miny = 0;
    int maxx = -1;
    int maxy = -1;
    if (pm == NULL || pm->pixels == NULL)
        return 0;
    for (int py = 0; py < pm->h; py++) {
        for (int px = 0; px < pm->w; px++) {
            if ((pm->pixels[py * pm->w + px] & 0x00ffffffU) == 0U)
                continue;
            if (maxx < 0) { minx = px; miny = py; }
            if (px < minx) minx = px;
            if (py < miny) miny = py;
            if (px > maxx) maxx = px;
            if (py > maxy) maxy = py;
        }
    }
    if (maxx < 0)
        return 0;
    rects[0].x = (int16_t)(minx + xo);
    rects[0].y = (int16_t)(miny + yo);
    rects[0].w = (uint16_t)(maxx - minx + 1);
    rects[0].h = (uint16_t)(maxy - miny + 1);
    return 1;
}

static void shape_handle_mask(int c, const uint8_t *req)
{
    uint8_t op = req[4];
    uint8_t kind = req[5];
    struct x11_window *w = x11_window_at(xw_u32(req + 8));
    struct x11_rect rects[X11_MAX_SHAPE_RECTS];
    int n = shape_bbox_from_pixmap(x11_pixmap_at(xw_u32(req + 16)),
                                   xw_i16(req + 12), xw_i16(req + 14), rects);
    shape_store_rects(w, kind, op, rects, n);
    x11_mark_dirty();
    (void)c;
}

static void shape_handle_combine(int c, const uint8_t *req)
{
    uint8_t op = req[4];
    uint8_t kind = req[5];
    uint8_t src_kind = req[6];
    struct x11_window *w = x11_window_at(xw_u32(req + 8));
    struct x11_window *src = x11_window_at(xw_u32(req + 16));
    struct x11_rect srcrects[X11_MAX_SHAPE_RECTS];
    int n = 0;
    shape_get_rects_list(src, src_kind, srcrects, &n);
    shape_store_rects(w, kind, op, srcrects, n);
    (void)c;
}

static void shape_handle_offset(int c, const uint8_t *req)
{
    struct x11_window *w = x11_window_at(xw_u32(req + 8));
    uint8_t kind = req[5];
    int16_t xo = xw_i16(req + 12);
    int16_t yo = xw_i16(req + 14);
    struct x11_rect *r;
    int n;
    if (w == NULL)
        return;
    r = (kind == X11_SHAPE_CLIP) ? w->shape_clip : w->shape_bounding;
    n = (kind == X11_SHAPE_CLIP) ? w->n_shape_clip : w->n_shape_bounding;
    for (int i = 0; i < n; i++) {
        r[i].x = (int16_t)(r[i].x + xo);
        r[i].y = (int16_t)(r[i].y + yo);
    }
    (void)c;
}

static void shape_bounding_box(const struct x11_window *w, uint8_t *rep)
{
    int bx0 = 0;
    int by0 = 0;
    int bx1 = -1;
    int by1 = -1;
    if (w == NULL || w->n_shape_bounding <= 0)
        return;
    rep[8] = 1;
    for (int i = 0; i < w->n_shape_bounding; i++) {
        int x0 = w->shape_bounding[i].x;
        int y0 = w->shape_bounding[i].y;
        int x1 = x0 + w->shape_bounding[i].w;
        int y1 = y0 + w->shape_bounding[i].h;
        if (bx1 < 0) { bx0 = x0; by0 = y0; bx1 = x1; by1 = y1; }
        if (x0 < bx0) bx0 = x0;
        if (y0 < by0) by0 = y0;
        if (x1 > bx1) bx1 = x1;
        if (y1 > by1) by1 = y1;
    }
    xw_put16(rep + 12, (uint16_t)(int16_t)bx0);
    xw_put16(rep + 14, (uint16_t)(int16_t)by0);
    xw_put16(rep + 16, (uint16_t)(bx1 - bx0));
    xw_put16(rep + 18, (uint16_t)(by1 - by0));
}

static void shape_handle_query_extents(int c, const uint8_t *req)
{
    struct x11_window *w = x11_window_at(xw_u32(req + 4));
    uint8_t rep[64];
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    shape_bounding_box(w, rep);
    if (w != NULL && w->n_shape_clip > 0) {
        rep[9] = 1;
        xw_put16(rep + 20, (uint16_t)w->shape_clip[0].x);
        xw_put16(rep + 22, (uint16_t)w->shape_clip[0].y);
        xw_put16(rep + 24, w->shape_clip[0].w);
        xw_put16(rep + 26, w->shape_clip[0].h);
    }
    x11_send_reply_raw(c, rep);
}

static void shape_handle_get_rectangles(int c, const uint8_t *req)
{
    struct x11_window *w = x11_window_at(xw_u32(req + 4));
    uint8_t kind = req[8];
    struct x11_rect rects[X11_MAX_SHAPE_RECTS];
    uint8_t out[64 + X11_MAX_SHAPE_RECTS * 8];
    int n = 0;
    shape_get_rects_list(w, kind, rects, &n);
    memset(out, 0, sizeof(out));
    out[0] = 1;
    xw_put32(out + 8, (uint32_t)n);
    xw_put32(out + 4, (uint32_t)n * 2U);
    for (int i = 0; i < n; i++) {
        xw_put16(out + 32U + (uint32_t)i * 8U + 0, (uint16_t)rects[i].x);
        xw_put16(out + 32U + (uint32_t)i * 8U + 2, (uint16_t)rects[i].y);
        xw_put16(out + 32U + (uint32_t)i * 8U + 4, rects[i].w);
        xw_put16(out + 32U + (uint32_t)i * 8U + 6, rects[i].h);
    }
    x11_send_reply(c, out, 32U + (uint32_t)n * 8U);
}

static void handle_shape_req(int c, const uint8_t *req, uint32_t len)
{
    uint8_t minor = req[1];
    uint8_t rep[64];

    switch (minor) {
    case X11_SHAPE_QUERY_VERSION:
        shape_reply_version(c);
        break;
    case X11_SHAPE_RECTANGLES:
        shape_handle_rectangles(c, req, len);
        break;
    case X11_SHAPE_MASK:
        shape_handle_mask(c, req);
        break;
    case X11_SHAPE_COMBINE:
        shape_handle_combine(c, req);
        break;
    case X11_SHAPE_OFFSET:
        shape_handle_offset(c, req);
        break;
    case X11_SHAPE_QUERY_EXTENTS:
        shape_handle_query_extents(c, req);
        break;
    case X11_SHAPE_SELECT_INPUT:
        break;
    case X11_SHAPE_INPUT_SELECTED:
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 0;
        x11_send_reply_raw(c, rep);
        break;
    case X11_SHAPE_GET_RECTANGLES:
        shape_handle_get_rectangles(c, req);
        break;
    default:
        break;
    }
}

static const struct {
    uint16_t w;
    uint16_t h;
    uint32_t id;
    const char *name;
} randr_modes[] = {
    { 640U, 480U, 0x00000100U, "640x480" },
    { 800U, 600U, 0x00000101U, "800x600" },
    { 1024U, 768U, 0x00000102U, "1024x768" },
    { 1280U, 720U, 0x00000103U, "1280x720" },
    { 1280U, 800U, 0x00000104U, "1280x800" },
    { 1600U, 900U, 0x00000105U, "1600x900" },
    { 1920U, 1080U, 0x00000106U, "1920x1080" },
    { 2560U, 1600U, 0x00000107U, "2560x1600" },
};

#define RANDR_MODE_COUNT 8

static int randr_current_mode_index(void)
{
    for (int i = 0; i < RANDR_MODE_COUNT; i++) {
        if (randr_modes[i].w == x11_screen_width && randr_modes[i].h == x11_screen_height)
            return i;
    }
    return 0;
}

static void randr_set_mode_index(int idx)
{
    if (idx < 0 || idx >= RANDR_MODE_COUNT)
        return;
    if (x11_fb_set_mode(randr_modes[idx].w, randr_modes[idx].h) < 0)
        return;
    x11_mark_dirty();
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *w = &x11_windows[i];
        if (!w->used)
            continue;
        if (w->is_root) {
            w->w = (uint16_t)x11_screen_width;
            w->h = (uint16_t)x11_screen_height;
        } else if (!w->is_frame && w->mapped) {
            x11_send_configure_notify(w);
        }
    }
}

static void randr_reply_version(int c)
{
    uint8_t rep[32];
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    xw_put32(rep + 8, 1U);
    xw_put32(rep + 12, 2U);
    x11_send_reply_raw(c, rep);
}

static void randr_put_sizes(uint8_t *rep, uint32_t base)
{
    for (int i = 0; i < RANDR_MODE_COUNT; i++) {
        uint32_t off = base + (uint32_t)i * 8U;
        xw_put16(rep + off + 0, randr_modes[i].w);
        xw_put16(rep + off + 2, randr_modes[i].h);
        xw_put16(rep + off + 4, (uint16_t)((randr_modes[i].w * 25U) / 96U));
        xw_put16(rep + off + 6, (uint16_t)((randr_modes[i].h * 25U) / 96U));
    }
}

static void randr_reply_screen_info(int c, const uint8_t *req)
{
    uint8_t rep[160];
    uint32_t root = xw_u32(req + 4);
    uint32_t sizes_bytes = RANDR_MODE_COUNT * 8U;
    uint32_t extra = sizes_bytes + 4U;
    int cur = randr_current_mode_index();
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    xw_put32(rep + 8, root);
    xw_put32(rep + 12, x11_time_now);
    xw_put32(rep + 16, x11_time_now);
    xw_put16(rep + 20, (uint16_t)RANDR_MODE_COUNT);
    xw_put16(rep + 22, (uint16_t)cur);
    xw_put16(rep + 24, 1U);
    xw_put16(rep + 26, 60U);
    xw_put16(rep + 28, 1U);
    xw_put32(rep + 4, extra / 4U);
    rep[1] = 0x0fU;
    randr_put_sizes(rep, 32U);
    xw_put16(rep + 32 + sizes_bytes, 60U);
    xw_put16(rep + 32 + sizes_bytes + 2, 0U);
    x11_send_reply(c, rep, 32U + extra);
}

static void randr_reply_set_config(int c, const uint8_t *req)
{
    uint8_t rep[32];
    int size_id = (int)xw_u16(req + 16);
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    if (size_id < 0 || size_id >= RANDR_MODE_COUNT) {
        rep[1] = 2;
    } else {
        randr_set_mode_index(size_id);
        rep[1] = 0;
        xw_put32(rep + 8, x11_time_now);
        xw_put32(rep + 12, x11_time_now);
        xw_put32(rep + 16, X11_ROOT_WINDOW);
        xw_put16(rep + 20, 0U);
    }
    x11_send_reply_raw(c, rep);
}

static void randr_reply_size_range(int c)
{
    uint8_t rep[32];
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    xw_put16(rep + 8, 640U);
    xw_put16(rep + 10, 480U);
    xw_put16(rep + 12, 2560U);
    xw_put16(rep + 14, 1600U);
    x11_send_reply_raw(c, rep);
}

static void randr_reply_crtc_info(int c)
{
    uint8_t rep[32];
    int cur = randr_current_mode_index();
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    rep[1] = 0;
    xw_put32(rep + 8, x11_time_now);
    xw_put16(rep + 12, 0U);
    xw_put16(rep + 14, 0U);
    xw_put16(rep + 16, (uint16_t)x11_screen_width);
    xw_put16(rep + 18, (uint16_t)x11_screen_height);
    xw_put32(rep + 20, randr_modes[cur].id);
    xw_put16(rep + 24, 1U);
    xw_put16(rep + 26, 1U);
    xw_put16(rep + 28, 0U);
    xw_put16(rep + 30, 0U);
    x11_send_reply_raw(c, rep);
}

static int randr_mode_index_by_id(uint32_t mode)
{
    for (int i = 0; i < RANDR_MODE_COUNT; i++) {
        if (randr_modes[i].id == mode)
            return i;
    }
    return -1;
}

static void randr_reply_set_crtc_config(int c, const uint8_t *req)
{
    uint8_t rep[32];
    int found = randr_mode_index_by_id(xw_u32(req + 20));
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    if (found < 0) {
        rep[1] = 2;
    } else {
        randr_set_mode_index(found);
        rep[1] = 0;
        xw_put32(rep + 8, x11_time_now);
    }
    x11_send_reply_raw(c, rep);
}

static uint32_t randr_put_mode_entry(uint8_t *out, uint32_t off, int i)
{
    uint32_t nm = (uint32_t)strlen(randr_modes[i].name);
    memset(out + off, 0, 32);
    xw_put32(out + off + 0, randr_modes[i].id);
    xw_put16(out + off + 4, randr_modes[i].w);
    xw_put16(out + off + 6, randr_modes[i].h);
    xw_put32(out + off + 8, 65000U);
    xw_put16(out + off + 12, randr_modes[i].w + 8U);
    xw_put16(out + off + 14, randr_modes[i].w + 16U);
    xw_put16(out + off + 16, randr_modes[i].w + 32U);
    xw_put16(out + off + 18, 0U);
    xw_put16(out + off + 20, randr_modes[i].h + 1U);
    xw_put16(out + off + 22, randr_modes[i].h + 2U);
    xw_put16(out + off + 24, randr_modes[i].h + 8U);
    xw_put16(out + off + 26, (uint16_t)nm);
    xw_put32(out + off + 28, 0x00000002U);
    return off + 32U;
}

static void randr_reply_resources(int c)
{
    uint8_t out[400];
    uint32_t off = 32U;
    uint32_t names_off;
    memset(out, 0, sizeof(out));
    out[0] = 1;
    xw_put32(out + 8, x11_time_now);
    xw_put32(out + 12, x11_time_now);
    xw_put16(out + 16, 1U);
    xw_put16(out + 18, 1U);
    xw_put16(out + 20, (uint16_t)RANDR_MODE_COUNT);
    xw_put32(out + off, 0x000000c1U); off += 4;
    xw_put32(out + off, 0x000000c2U); off += 4;
    for (int i = 0; i < RANDR_MODE_COUNT; i++)
        off = randr_put_mode_entry(out, off, i);
    for (int i = 0; i < RANDR_MODE_COUNT; i++) {
        uint32_t nm = (uint32_t)strlen(randr_modes[i].name);
        memcpy(out + off, randr_modes[i].name, nm);
        off += xw_pad4(nm);
    }
    names_off = off - (32U + 8U + RANDR_MODE_COUNT * 32U);
    xw_put16(out + 22, (uint16_t)names_off);
    xw_put32(out + 4, (off - 32U) / 4U);
    x11_send_reply(c, out, off);
}

static void handle_randr_req(int c, const uint8_t *req, uint32_t len)
{
    uint8_t minor = req[1];
    (void)len;

    switch (minor) {
    case X11_RANDR_QUERY_VERSION:
        randr_reply_version(c);
        break;
    case X11_RANDR_GET_SCREEN_INFO:
        randr_reply_screen_info(c, req);
        break;
    case X11_RANDR_SET_SCREEN_CONFIG:
        randr_reply_set_config(c, req);
        break;
    case X11_RANDR_SELECT_INPUT:
        break;
    case X11_RANDR_GET_SCREEN_SIZE_RANGE:
        randr_reply_size_range(c);
        break;
    case X11_RANDR_GET_CRTC_INFO:
        randr_reply_crtc_info(c);
        break;
    case X11_RANDR_SET_CRTC_CONFIG:
        randr_reply_set_crtc_config(c, req);
        break;
    case X11_RANDR_GET_SCREEN_RESOURCES:
    case X11_RANDR_GET_SCREEN_RESOURCES_CURRENT:
        randr_reply_resources(c);
        break;
    default:
        break;
    }
}

/* ---------- RENDER subset ---------- */

struct x11_render_picture {
    int used;
    uint32_t id;
    int client;
    uint32_t drawable;
    int solid;
    uint32_t color;
    uint16_t alpha;
};

static struct x11_render_picture rpics[128];

static struct x11_render_picture *rpic_at(uint32_t id)
{
    for (int i = 0; i < 128; i++) {
        if (rpics[i].used && rpics[i].id == id)
            return &rpics[i];
    }
    return NULL;
}

static struct x11_render_picture *rpic_alloc(int client, uint32_t pid)
{
    for (int i = 0; i < 128; i++) {
        if (!rpics[i].used) {
            struct x11_render_picture *p = &rpics[i];
            memset(p, 0, sizeof(*p));
            p->used = 1;
            p->id = pid;
            p->client = client;
            p->alpha = 0xffffU;
            return p;
        }
    }
    return NULL;
}

#define X11_MAX_GLYPHSETS 16
#define X11_MAX_GLYPHS_PER_SET 1024

struct x11_glyph {
    int used;
    uint32_t gid;
    int width;
    int height;
    int x;
    int y;
    int x_off;
    int y_off;
    int stride;
    int bytes_per_pixel;
    int nbytes;
    uint8_t *data;
};

struct x11_glyphset {
    int used;
    uint32_t id;
    int format;
    struct x11_glyph glyphs[X11_MAX_GLYPHS_PER_SET];
};

static struct x11_glyphset glyphsets[X11_MAX_GLYPHSETS];

static struct x11_glyphset *glyphset_at(uint32_t id)
{
    for (int i = 0; i < X11_MAX_GLYPHSETS; i++) {
        if (glyphsets[i].used && glyphsets[i].id == id)
            return &glyphsets[i];
    }
    return NULL;
}

static struct x11_glyphset *glyphset_alloc(uint32_t id, int format)
{
    struct x11_glyphset *gs = glyphset_at(id);
    if (gs != NULL)
        return gs;
    for (int i = 0; i < X11_MAX_GLYPHSETS; i++) {
        if (!glyphsets[i].used) {
            gs = &glyphsets[i];
            memset(gs, 0, sizeof(*gs));
            gs->used = 1;
            gs->id = id;
            gs->format = format;
            return gs;
        }
    }
    return NULL;
}

static struct x11_glyph *glyph_at(struct x11_glyphset *gs, uint32_t gid)
{
    if (gs == NULL)
        return NULL;
    for (int i = 0; i < X11_MAX_GLYPHS_PER_SET; i++) {
        if (gs->glyphs[i].used && gs->glyphs[i].gid == gid)
            return &gs->glyphs[i];
    }
    return NULL;
}

static struct x11_glyph *glyph_alloc(struct x11_glyphset *gs, uint32_t gid)
{
    struct x11_glyph *g = glyph_at(gs, gid);
    if (g != NULL) {
        free(g->data);
        memset(g, 0, sizeof(*g));
        g->used = 1;
        g->gid = gid;
        return g;
    }
    for (int i = 0; i < X11_MAX_GLYPHS_PER_SET; i++) {
        if (!gs->glyphs[i].used) {
            g = &gs->glyphs[i];
            memset(g, 0, sizeof(*g));
            g->used = 1;
            g->gid = gid;
            return g;
        }
    }
    return NULL;
}

static void render_reply_version(int c)
{
    uint8_t rep[32];
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    xw_put32(rep + 8, 0U);
    xw_put32(rep + 12, 11U);
    x11_send_reply_raw(c, rep);
}

static void render_reply_formats(int c)
{
    uint8_t rep[256];
    uint32_t off = 32U;
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    xw_put32(rep + 8, 1U);
    xw_put32(rep + 12, 1U);
    xw_put32(rep + 16, 1U);
    xw_put32(rep + 20, 1U);
    xw_put32(rep + 24, 0U);
    xw_put32(rep + off + 0, 1U);
    rep[off + 4] = 1U;
    rep[off + 5] = 32U;
    xw_put16(rep + off + 6, 0U);
    xw_put16(rep + off + 8, 16U);
    xw_put16(rep + off + 10, 0xffU);
    xw_put16(rep + off + 12, 8U);
    xw_put16(rep + off + 14, 0xffU);
    xw_put16(rep + off + 16, 0U);
    xw_put16(rep + off + 18, 0xffU);
    xw_put16(rep + off + 20, 24U);
    xw_put16(rep + off + 22, 0xffU);
    xw_put32(rep + off + 24, 0U);
    off += 28U;
    xw_put32(rep + off + 0, 1U);
    xw_put32(rep + off + 4, 0U);
    off += 8U;
    rep[off] = 24U;
    xw_put16(rep + off + 2, 1U);
    xw_put32(rep + off + 4, 0U);
    off += 8U;
    xw_put32(rep + off + 0, X11_ROOT_VISUAL);
    xw_put32(rep + off + 4, 1U);
    off += 8U;
    xw_put32(rep + 4, (off - 32U) / 4U);
    x11_send_reply(c, rep, off);
}

static void render_handle_create_picture(int c, const uint8_t *req)
{
    struct x11_render_picture *p = rpic_alloc(c, xw_u32(req + 4));
    if (p != NULL) {
        p->drawable = xw_u32(req + 8);
        p->solid = 0;
    }
}

static void render_handle_solid_fill(int c, const uint8_t *req)
{
    struct x11_render_picture *p = rpic_alloc(c, xw_u32(req + 4));
    uint16_t red = xw_u16(req + 8);
    uint16_t green = xw_u16(req + 10);
    uint16_t blue = xw_u16(req + 12);
    uint16_t alpha = xw_u16(req + 14);
    if (p == NULL)
        return;
    p->solid = 1;
    p->color = 0xff000000U | ((uint32_t)(red >> 8) << 16) |
               ((uint32_t)(green >> 8) << 8) | (uint32_t)(blue >> 8);
    p->alpha = alpha;
}

struct render_blend {
    uint32_t scolor;
    uint32_t a;
};

static void render_blend_px(uint32_t *dp, uint32_t dw, int dx, int dy,
                            const struct render_blend *bl)
{
    uint32_t dc = dp[(uint32_t)dy * dw + (uint32_t)dx];
    uint32_t r = (((bl->scolor >> 16) & 0xffU) * bl->a +
                  ((dc >> 16) & 0xffU) * (65535U - bl->a)) / 65535U;
    uint32_t g = (((bl->scolor >> 8) & 0xffU) * bl->a +
                  ((dc >> 8) & 0xffU) * (65535U - bl->a)) / 65535U;
    uint32_t b = ((bl->scolor & 0xffU) * bl->a +
                  (dc & 0xffU) * (65535U - bl->a)) / 65535U;
    dp[(uint32_t)dy * dw + (uint32_t)dx] = 0xff000000U | (r << 16) | (g << 8) | b;
}

struct render_sources {
    const struct x11_render_picture *src;
    const struct x11_render_picture *mask;
    const uint32_t *sp;
    const uint32_t *mp;
    uint32_t sw;
    uint32_t sh;
    uint32_t mw;
    uint32_t mh;
    int16_t xsrc;
    int16_t ysrc;
};

static int render_compute_blend(const struct render_sources *rs, int x, int y,
                                struct render_blend *bl)
{
    bl->a = 0xffffU;
    if (rs->src == NULL)
        return 0;
    if (rs->src->solid) {
        bl->scolor = rs->src->color;
        bl->a = rs->src->alpha;
    } else {
        int sx = rs->xsrc + x;
        int sy = rs->ysrc + y;
        if (rs->sp == NULL || sx < 0 || sy < 0 ||
            sx >= (int)rs->sw || sy >= (int)rs->sh)
            return 0;
        bl->scolor = rs->sp[(uint32_t)sy * rs->sw + (uint32_t)sx] | 0xff000000U;
    }
    if (rs->mask == NULL)
        return 1;
    if (rs->mask->solid) {
        bl->a = (uint32_t)(((uint64_t)bl->a * rs->mask->alpha) / 65535U);
        return 1;
    }
    if (rs->mp == NULL)
        return 1;
    {
        int mx = rs->xsrc + x;
        int my = rs->ysrc + y;
        uint32_t mc;
        if (mx < 0 || my < 0 || mx >= (int)rs->mw || my >= (int)rs->mh)
            return 0;
        mc = rs->mp[(uint32_t)my * rs->mw + (uint32_t)mx];
        bl->a = (uint32_t)(((uint64_t)bl->a * ((mc >> 24) & 0xffU)) / 255U);
    }
    return 1;
}

static void render_handle_composite(int c, const uint8_t *req)
{
    struct x11_render_picture *dst = rpic_at(xw_u32(req + 16));
    struct render_sources rs;
    uint32_t dw = 0;
    uint32_t dh = 0;
    uint8_t dd = 0;
    uint32_t *dp;
    int16_t xdst = xw_i16(req + 28);
    int16_t ydst = xw_i16(req + 30);
    int w = (int)xw_u16(req + 32);
    int h = (int)xw_u16(req + 34);

    (void)c;
    if (dst == NULL)
        return;
    dp = x11_drawable_pixels(dst->drawable, &dw, &dh, &dd);
    if (dp == NULL)
        return;
    memset(&rs, 0, sizeof(rs));
    rs.src = rpic_at(xw_u32(req + 8));
    rs.mask = rpic_at(xw_u32(req + 12));
    rs.xsrc = xw_i16(req + 20);
    rs.ysrc = xw_i16(req + 22);
    if (rs.src != NULL && !rs.src->solid)
        rs.sp = x11_drawable_pixels(rs.src->drawable, &rs.sw, &rs.sh, &dd);
    if (rs.mask != NULL && !rs.mask->solid)
        rs.mp = x11_drawable_pixels(rs.mask->drawable, &rs.mw, &rs.mh, &dd);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int dx = xdst + x;
            int dy = ydst + y;
            struct render_blend bl;
            if (dx < 0 || dy < 0 || dx >= (int)dw || dy >= (int)dh)
                continue;
            if (render_compute_blend(&rs, x, y, &bl))
                render_blend_px(dp, dw, dx, dy, &bl);
        }
    }
}

static void render_blend_rect(uint32_t *dp, uint32_t dw, uint32_t dh, /* NOSONAR: wire-helper signature */
                              int rx, int ry, int rw, int rh,
                              uint32_t color, uint16_t alpha)
{
    for (int y = ry; y < ry + rh; y++) {
        for (int x = rx; x < rx + rw; x++) {
            struct render_blend bl;
            if (x < 0 || y < 0 || x >= (int)dw || y >= (int)dh)
                continue;
            bl.scolor = color;
            bl.a = alpha;
            render_blend_px(dp, dw, x, y, &bl);
        }
    }
}

static void render_handle_fill_rectangles(int c, const uint8_t *req, uint32_t len)
{
    struct x11_render_picture *dst = rpic_at(xw_u32(req + 8));
    uint16_t red = xw_u16(req + 12);
    uint16_t green = xw_u16(req + 14);
    uint16_t blue = xw_u16(req + 16);
    uint16_t alpha = xw_u16(req + 18);
    uint32_t color = 0xff000000U | ((uint32_t)(red >> 8) << 16) |
                     ((uint32_t)(green >> 8) << 8) | (uint32_t)(blue >> 8);
    uint32_t dw = 0;
    uint32_t dh = 0;
    uint8_t dd = 0;
    uint32_t *dp;
    int n = (int)((len - 20U) / 8U);

    (void)c;
    if (dst == NULL)
        return;
    dp = x11_drawable_pixels(dst->drawable, &dw, &dh, &dd);
    if (dp == NULL)
        return;
    for (int i = 0; i < n; i++) {
        int rx = xw_i16(req + 20U + (uint32_t)i * 8U);
        int ry = xw_i16(req + 22U + (uint32_t)i * 8U);
        int rw = xw_u16(req + 24U + (uint32_t)i * 8U);
        int rh = xw_u16(req + 26U + (uint32_t)i * 8U);
        if (alpha == 0xffffU)
            x11_fill_rect_px(x11_surface_make(dp, dw, dh), rx, ry, rw, rh, color);
        else
            render_blend_rect(dp, dw, dh, rx, ry, rw, rh, color, alpha);
    }
}

static void render_handle_create_glyphset(int c, const uint8_t *req)
{
    (void)c;
    glyphset_alloc(xw_u32(req + 4), (int)xw_u32(req + 8));
}

static void render_handle_free_glyphset(int c, const uint8_t *req)
{
    struct x11_glyphset *gs = glyphset_at(xw_u32(req + 4));
    (void)c;
    if (gs == NULL)
        return;
    for (int i = 0; i < X11_MAX_GLYPHS_PER_SET; i++) {
        if (gs->glyphs[i].data != NULL)
            free(gs->glyphs[i].data);
    }
    memset(gs, 0, sizeof(*gs));
}

static void render_handle_add_glyph(int c, const uint8_t *req, uint32_t len)
{
    uint32_t gsid = xw_u32(req + 4);
    uint32_t gid = xw_u32(req + 8);
    uint32_t nbytes = xw_u32(req + 24);
    struct x11_glyphset *gs = glyphset_at(gsid);
    struct x11_glyph *g;
    int bpp;

    (void)c;
    if (gs == NULL || 28U + nbytes > len)
        return;
    g = glyph_alloc(gs, gid);
    if (g == NULL)
        return;
    bpp = (gs->format == 2U) ? 4 : 1;
    g->width = (int)xw_u16(req + 12);
    g->height = (int)xw_u16(req + 14);
    g->x = (int)xw_i16(req + 16);
    g->y = (int)xw_i16(req + 18);
    g->x_off = (int)xw_i16(req + 20);
    g->y_off = (int)xw_i16(req + 22);
    g->bytes_per_pixel = bpp;
    g->nbytes = (int)nbytes;
    g->stride = (g->height > 0) ? (int)(nbytes / (uint32_t)g->height) : (g->width * bpp);
    g->data = (uint8_t *)malloc(nbytes > 0U ? nbytes : 1U);
    if (g->data == NULL) {
        g->used = 0;
        return;
    }
    if (nbytes > 0U)
        memcpy(g->data, req + 28, nbytes);
}

static void render_handle_composite_text(int c, const uint8_t *req, uint32_t len,
                                         int glyph_bytes)
{
    struct x11_render_picture *dst = rpic_at(xw_u32(req + 12));
    struct x11_render_picture *src = rpic_at(xw_u32(req + 8));
    uint32_t nelt = xw_u32(req + 20);
    uint32_t dw = 0, dh = 0;
    uint8_t dd = 0;
    uint32_t *dp;
    uint32_t off = 24U;
    int pen_x = 0;
    int pen_y = 0;
    uint32_t color = 0xff000000U;
    uint32_t salpha = 0xffffU;

    (void)c;
    (void)len;
    if (dst == NULL)
        return;
    if (src != NULL) {
        if (src->solid)
            color = src->color;
        salpha = src->alpha;
    }
    dp = x11_drawable_pixels(dst->drawable, &dw, &dh, &dd);
    if (dp == NULL)
        return;

    for (uint32_t e = 0; e < nelt; e++) {
        uint32_t gsid;
        int dx;
        int dy;
        uint32_t n;
        uint32_t gbytes;
        struct x11_glyphset *gs;

        if (off + 12U > len)
            break;
        gsid = xw_u32(req + off);
        dx = (int)xw_i16(req + off + 4);
        dy = (int)xw_i16(req + off + 6);
        n = xw_u32(req + off + 8);
        off += 12U;
        pen_x += dx;
        pen_y += dy;
        gbytes = (uint32_t)(n * (uint32_t)glyph_bytes);
        if (off + gbytes > len)
            break;
        gs = glyphset_at(gsid);
        for (uint32_t i = 0; i < n; i++) {
            uint32_t gid = 0;
            struct x11_glyph *g;
            int gx;
            int gy;

            if (glyph_bytes == 1)
                gid = (uint32_t)req[off + i];
            else if (glyph_bytes == 2)
                gid = (uint32_t)xw_u16(req + off + i * 2U);
            else
                gid = xw_u32(req + off + i * 4U);
            g = glyph_at(gs, gid);
            if (g == NULL)
                continue;
            gx = pen_x - g->x;
            gy = pen_y - g->y;
            for (int row = 0; row < g->height; row++) {
                int py = gy + row;
                const uint8_t *rp;
                if (py < 0 || py >= (int)dh)
                    continue;
                rp = g->data + (size_t)row * (size_t)g->stride;
                for (int col = 0; col < g->width; col++) {
                    int px = gx + col;
                    uint32_t mask;
                    uint32_t a;
                    struct render_blend bl;
                    if (px < 0 || px >= (int)dw)
                        continue;
                    if (g->bytes_per_pixel == 1) {
                        mask = rp[col];
                    } else {
                        mask = (uint32_t)rp[col * 4 + 3];
                    }
                    if (mask == 0U)
                        continue;
                    a = (mask * (salpha >> 8)) / 255U;
                    bl.scolor = color;
                    bl.a = a * 257U;
                    render_blend_px(dp, dw, px, py, &bl);
                }
            }
            pen_x += g->x_off;
            pen_y += g->y_off;
        }
        off += xw_pad4(gbytes);
    }
}

static void handle_render_req(int c, const uint8_t *req, uint32_t len)
{
    uint8_t minor = req[1];

    switch (minor) {
    case X11_RENDER_QUERY_VERSION:
        render_reply_version(c);
        break;
    case X11_RENDER_QUERY_PICT_FORMATS:
        render_reply_formats(c);
        break;
    case X11_RENDER_CREATE_PICTURE:
        render_handle_create_picture(c, req);
        break;
    case X11_RENDER_FREE_PICTURE: {
        struct x11_render_picture *p = rpic_at(xw_u32(req + 4));
        if (p != NULL)
            p->used = 0;
        break;
    }
    case 33:
        render_handle_solid_fill(c, req);
        break;
    case X11_RENDER_COMPOSITE:
        render_handle_composite(c, req);
        break;
    case X11_RENDER_FILL_RECTANGLES:
        render_handle_fill_rectangles(c, req, len);
        break;
    case X11_RENDER_CREATE_GLYPHSET:
        render_handle_create_glyphset(c, req);
        break;
    case X11_RENDER_FREE_GLYPHSET:
        render_handle_free_glyphset(c, req);
        break;
    case X11_RENDER_ADD_GLYPH:
        render_handle_add_glyph(c, req, len);
        break;
    case X11_RENDER_COMPOSITE_TEXT8:
        render_handle_composite_text(c, req, len, 1);
        break;
    case X11_RENDER_COMPOSITE_TEXT16:
        render_handle_composite_text(c, req, len, 2);
        break;
    case X11_RENDER_COMPOSITE_TEXT32:
        render_handle_composite_text(c, req, len, 4);
        break;
    default:
        break;
    }
}

/* ---------- request dispatch ---------- */

static void draw_clear_area(int c, const uint8_t *req)
{
    uint16_t x;
    uint16_t y;
    uint16_t ww;
    uint16_t hh;
    struct x11_window *w = x11_window_at(xw_u32(req + 4));
    (void)c;
    if (w == NULL || w->pixels == NULL)
        return;
    x = xw_u16(req + 8);
    y = xw_u16(req + 10);
    ww = xw_u16(req + 12);
    hh = xw_u16(req + 14);
    if (ww == 0U) ww = (uint16_t)(w->w - x);
    if (hh == 0U) hh = (uint16_t)(w->h - y);
    x11_fill_rect_px(x11_surface_make(w->pixels, w->w, w->h), x, y, ww, hh, w->bg_pixel);
    if (req[1]) {
        uint8_t ev[32];
        memset(ev, 0, sizeof(ev));
        ev[0] = X11_EV_EXPOSE;
        xw_put32(ev + 4, w->id);
        xw_put16(ev + 8, x);
        xw_put16(ev + 10, y);
        xw_put16(ev + 12, ww);
        xw_put16(ev + 14, hh);
        x11_emit_event(w->id, ev, X11_MASK_EXPOSURE);
    }
}

static void draw_copy_area(int c, const uint8_t *req)
{
    uint32_t src_id = xw_u32(req + 4);
    uint32_t dst_id = xw_u32(req + 8);
    int sx = xw_i16(req + 16);
    int sy = xw_i16(req + 18);
    int dx = xw_i16(req + 20);
    int dy = xw_i16(req + 22);
    int cw = xw_u16(req + 24);
    int ch = xw_u16(req + 26);
    uint32_t dw = 0;
    uint32_t dh = 0;
    uint32_t sw = 0;
    uint32_t sh = 0;
    uint8_t td = 0;
    uint32_t *sp = x11_drawable_pixels(src_id, &sw, &sh, &td);
    uint32_t *tp = x11_drawable_pixels(dst_id, &dw, &dh, &td);
    (void)c;
    if (sp == NULL || tp == NULL)
        return;
    for (int y = 0; y < ch; y++) {
        int ty = dy + y;
        int fy = sy + y;
        if (ty < 0 || fy < 0 || ty >= (int)dh || fy >= (int)sh)
            continue;
        for (int x = 0; x < cw; x++) {
            int tx = dx + x;
            int fx = sx + x;
            if (tx < 0 || fx < 0 || tx >= (int)dw || fx >= (int)sw)
                continue;
            tp[(uint32_t)ty * dw + (uint32_t)tx] = sp[(uint32_t)fy * sw + (uint32_t)fx];
        }
    }
}

static uint32_t put_image_color(const uint8_t *req, uint32_t len, uint8_t format,
                                uint16_t iw, int y, int x, uint32_t *off)
{
    if (format == 2U) {
        uint32_t color;
        if (*off + 4U > len)
            return 0U;
        color = xw_u32(req + *off);
        *off += 4U;
        return color | 0xff000000U;
    }
    {
        uint32_t rowbytes = (uint32_t)((iw + 31) / 32 * 4);
        uint32_t byte_off = (uint32_t)y * rowbytes + (uint32_t)(x / 8);
        if (24U + byte_off >= len)
            return 0U;
        return 0xff000000U | ((req[24U + byte_off] & (0x80U >> (x % 8))) ? 0x00ffffffU : 0U);
    }
}

static void draw_put_image(int c, const uint8_t *req, uint32_t len)
{
    uint8_t format = req[1];
    uint32_t gw = 0;
    uint32_t gh = 0;
    uint8_t gd = 0;
    uint32_t *dp = x11_drawable_pixels(xw_u32(req + 4), &gw, &gh, &gd);
    uint16_t iw = xw_u16(req + 12);
    uint16_t ih = xw_u16(req + 14);
    int16_t dx = xw_i16(req + 16);
    int16_t dy = xw_i16(req + 18);
    uint32_t off = 24U;
    (void)c;
    if (dp == NULL)
        return;
    for (int y = 0; y < (int)ih; y++) {
        for (int x = 0; x < (int)iw; x++) {
            int tx = dx + x;
            int ty = dy + y;
            uint32_t color = put_image_color(req, len, format, iw, y, x, &off);
            if (format == 2U && off > len)
                return;
            if (tx < 0 || ty < 0 || tx >= (int)gw || ty >= (int)gh)
                continue;
            dp[(uint32_t)ty * gw + (uint32_t)tx] = color;
        }
    }
}

static void draw_get_image(int c, const uint8_t *req)
{
    uint32_t gw = 0;
    uint32_t gh = 0;
    uint8_t gd = 0;
    uint32_t *dp = x11_drawable_pixels(xw_u32(req + 4), &gw, &gh, &gd);
    uint16_t iw = xw_u16(req + 12);
    uint16_t ih = xw_u16(req + 14);
    int16_t x0 = xw_i16(req + 8);
    int16_t y0 = xw_i16(req + 10);
    uint32_t total;
    uint32_t off = 32U;
    uint8_t *out;
    if (dp == NULL || (uint32_t)iw * ih > 2560U * 1600U)
        return;
    total = (uint32_t)iw * (uint32_t)ih * 4U;
    out = (uint8_t *)malloc(32U + total);
    if (out == NULL)
        return;
    memset(out, 0, 32U);
    out[0] = 1;
    out[1] = gd;
    xw_put32(out + 8, X11_ROOT_VISUAL);
    xw_put32(out + 4, total / 4U);
    for (int y = 0; y < ih; y++) {
        for (int x = 0; x < iw; x++) {
            int tx = x0 + x;
            int ty = y0 + y;
            uint32_t color = 0xff000000U;
            if (tx >= 0 && ty >= 0 && tx < (int)gw && ty < (int)gh)
                color = dp[(uint32_t)ty * gw + (uint32_t)tx];
            xw_put32(out + off, color);
            off += 4U;
        }
    }
    x11_send_reply(c, out, 32U + total);
    free(out);
}

static void draw_image_text8(int c, const uint8_t *req, uint32_t len)
{
    uint32_t slen = req[1];
    uint32_t gw = 0;
    uint32_t gh = 0;
    uint8_t gd = 0;
    uint32_t *dp = x11_drawable_pixels(xw_u32(req + 4), &gw, &gh, &gd);
    struct x11_gc *gc = x11_gc_at(xw_u32(req + 8));
    uint32_t fg = (gc ? gc->foreground : 0xff000000U) | 0xff000000U;
    int16_t x = xw_i16(req + 12);
    int16_t y = xw_i16(req + 14);
    (void)c;
    if (dp == NULL)
        return;
    if (16U + slen > len) slen = len - 16U;
    x11_text_px(x11_surface_make(dp, gw, gh), x, y,
                (const char *)(req + 16), slen, fg);
}

static void draw_poly_text8(int c, const uint8_t *req, uint32_t len)
{
    uint32_t gw = 0;
    uint32_t gh = 0;
    uint8_t gd = 0;
    uint32_t *dp = x11_drawable_pixels(xw_u32(req + 4), &gw, &gh, &gd);
    struct x11_gc *gc = x11_gc_at(xw_u32(req + 8));
    uint32_t fg = (gc ? gc->foreground : 0xff000000U) | 0xff000000U;
    int x = xw_i16(req + 12);
    int y = xw_i16(req + 14);
    uint32_t off = 16U;
    (void)c;
    if (dp == NULL)
        return;
    while (off < len) {
        uint8_t n = req[off++];
        if (n == 255U) {
            if (off + 4U > len)
                return;
            off += 4U;
            continue;
        }
        if (off + n > len)
            return;
        x11_text_px(x11_surface_make(dp, gw, gh), x, y,
                    (const char *)(req + off), n, fg);
        x += (int)n * 6;
        off = xw_pad4(off + n);
    }
}

static void draw_poly_points(const uint8_t *req, uint32_t len,
                             struct x11_surface s, uint32_t fg, int lines)
{
    int n = (int)((len - 12U) / 4U);
    int16_t px = 0;
    int16_t py = 0;
    for (int i = 0; i < n; i++) {
        int16_t x = xw_i16(req + 12U + (uint32_t)i * 4U);
        int16_t y = xw_i16(req + 14U + (uint32_t)i * 4U);
        if (!lines)
            x11_fill_rect_px(s, x, y, 1, 1, fg);
        else if (i > 0)
            x11_line_px(s, px, py, x, y, fg);
        px = x;
        py = y;
    }
}

static void draw_poly_segments(const uint8_t *req, uint32_t len,
                               struct x11_surface s, uint32_t fg)
{
    int n = (int)((len - 12U) / 8U);
    for (int i = 0; i < n; i++) {
        x11_line_px(s, xw_i16(req + 12U + (uint32_t)i * 8U),
                    xw_i16(req + 14U + (uint32_t)i * 8U),
                    xw_i16(req + 16U + (uint32_t)i * 8U),
                    xw_i16(req + 18U + (uint32_t)i * 8U), fg);
    }
}

static void draw_poly_rectangles(const uint8_t *req, uint32_t len,
                                 struct x11_surface s, uint32_t fg, int filled)
{
    int n = (int)((len - 12U) / 8U);
    for (int i = 0; i < n; i++) {
        int16_t rx = xw_i16(req + 12U + (uint32_t)i * 8U);
        int16_t ry = xw_i16(req + 14U + (uint32_t)i * 8U);
        uint16_t rw = xw_u16(req + 16U + (uint32_t)i * 8U);
        uint16_t rh = xw_u16(req + 18U + (uint32_t)i * 8U);
        if (filled) {
            x11_fill_rect_px(s, rx, ry, rw, rh, fg);
        } else {
            x11_line_px(s, rx, ry, rx + rw - 1, ry, fg);
            x11_line_px(s, rx, ry + rh - 1, rx + rw - 1, ry + rh - 1, fg);
            x11_line_px(s, rx, ry, rx, ry + rh - 1, fg);
            x11_line_px(s, rx + rw - 1, ry, rx + rw - 1, ry + rh - 1, fg);
        }
    }
}

static void draw_handle_shape_op(int c, const uint8_t *req, uint32_t len, uint8_t op)
{
    uint32_t gw = 0;
    uint32_t gh = 0;
    uint8_t gd = 0;
    uint32_t *dp = x11_drawable_pixels(xw_u32(req + 4), &gw, &gh, &gd);
    struct x11_gc *gc = x11_gc_at(xw_u32(req + 8));
    uint32_t fg = (gc ? gc->foreground : 0xff000000U) | 0xff000000U;
    struct x11_surface s;
    (void)c;
    if (dp == NULL)
        return;
    s = x11_surface_make(dp, gw, gh);
    if (op == X11_OP_POLY_POINT || op == X11_OP_POLY_LINE) {
        draw_poly_points(req, len, s, fg, op == X11_OP_POLY_LINE);
    } else if (op == X11_OP_POLY_SEGMENT) {
        draw_poly_segments(req, len, s, fg);
    } else if (op == X11_OP_POLY_FILL_RECTANGLE) {
        draw_poly_rectangles(req, len, s, fg, 1);
    } else {
        draw_poly_rectangles(req, len, s, fg, 0);
    }
}

static void handle_draw_request(int c, const uint8_t *req, uint32_t len)
{
    uint8_t op = req[0];

    switch (op) {
    case X11_OP_CLEAR_AREA:
        draw_clear_area(c, req);
        break;
    case X11_OP_COPY_AREA:
        draw_copy_area(c, req);
        break;
    case X11_OP_PUT_IMAGE:
        draw_put_image(c, req, len);
        break;
    case X11_OP_GET_IMAGE:
        draw_get_image(c, req);
        break;
    case X11_OP_IMAGE_TEXT8:
        draw_image_text8(c, req, len);
        break;
    case X11_OP_POLY_TEXT8:
        draw_poly_text8(c, req, len);
        break;
    case X11_OP_POLY_POINT:
    case X11_OP_POLY_LINE:
    case X11_OP_POLY_SEGMENT:
    case X11_OP_POLY_RECTANGLE:
    case X11_OP_POLY_FILL_RECTANGLE:
        draw_handle_shape_op(c, req, len, op);
        break;
    default:
        break;
    }
    if (op != X11_OP_GET_IMAGE)
        x11_mark_dirty();
}

static void dispatch_win_create(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_CREATE_WINDOW: {
        struct x11_window *w;
        if (len < 32U)
            break;
        struct x11_win_create cr;
        cr.client = c;
        cr.id = xw_u32(req + 4);
        cr.parent = xw_u32(req + 8);
        cr.x = xw_i16(req + 12);
        cr.y = xw_i16(req + 14);
        cr.w = xw_u16(req + 16);
        cr.h = xw_u16(req + 18);
        cr.bw = xw_u16(req + 20);
        cr.depth = req[1];
        cr.wclass = xw_u16(req + 22);
        cr.visual = xw_u32(req + 24);
        cr.mask = xw_u32(req + 28);
        cr.values = req + 32;
        w = x11_create_window(&cr);
        if (w == NULL)
            x11_send_error(c, X11_ERR_ALLOC, (uint16_t)seq, xw_u32(req + 4), op, 0);
        break;
    }
    case X11_OP_CHANGE_WINDOW_ATTRS: {
        struct x11_window *w = x11_window_at(xw_u32(req + 4));
        if (w == NULL)
            x11_send_error(c, X11_ERR_WINDOW, (uint16_t)seq, xw_u32(req + 4), op, 0);
        else
            x11_apply_window_attrs(w, c, xw_u32(req + 8), req + 12);
        break;
    }
    case X11_OP_GET_WINDOW_ATTRS: {
        struct x11_window *w = x11_window_at(xw_u32(req + 4));
        uint8_t rep[44];
        if (w == NULL) {
            x11_send_error(c, X11_ERR_WINDOW, (uint16_t)seq, xw_u32(req + 4), op, 0);
            break;
        }
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 0;
        xw_put32(rep + 4, 3U);
        xw_put32(rep + 8, X11_ROOT_VISUAL);
        xw_put16(rep + 12, w->class ? w->class : 1U);
        xw_put32(rep + 16, 0xffffffffU);
        rep[24] = 0;
        rep[25] = 1;
        rep[26] = w->mapped ? 2U : 0U;
        rep[27] = w->override_redirect ? 1U : 0U;
        xw_put32(rep + 28, w->colormap ? w->colormap : X11_DEFAULT_COLORMAP);
        xw_put32(rep + 32, w->all_event_mask);
        xw_put32(rep + 36, (c >= 0 && c < X11_MAX_CLIENTS) ?
                           w->client_masks[c] : w->event_mask);
        xw_put16(rep + 40, (uint16_t)w->do_not_propagate);
        x11_send_reply(c, rep, 44U);
        break;
    }
    case X11_OP_DESTROY_WINDOW:
        x11_destroy_window(xw_u32(req + 4), 1);
        break;
    default:
        break;
    }
}

static void dispatch_win_change(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_DESTROY_SUBWINDOWS: {
        uint32_t parent = xw_u32(req + 4);
        for (int i = 0; i < X11_MAX_WINDOWS; i++) {
            if (x11_windows[i].used && x11_windows[i].parent == parent)
                x11_destroy_window(x11_windows[i].id, 1);
        }
        break;
    }
    case X11_OP_CHANGE_SAVE_SET:
        break;
    case X11_OP_REPARENT_WINDOW: {
        struct x11_window *w = x11_window_at(xw_u32(req + 4));
        if (w != NULL && w->frame_id == 0U)
            x11_reparent_window(w, xw_u32(req + 8), xw_i16(req + 12),
                                xw_i16(req + 14), c);
        break;
    }
    default:
        break;
    }
}

static void dispatch_win_mapops(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_MAP_WINDOW: {
        struct x11_window *w = x11_window_at(xw_u32(req + 4));
        if (w != NULL)
            x11_map_window(w, c);
        break;
    }
    case X11_OP_MAP_SUBWINDOWS: {
        uint32_t parent = xw_u32(req + 4);
        for (int i = 0; i < X11_MAX_WINDOWS; i++) {
            if (x11_windows[i].used && x11_windows[i].parent == parent)
                x11_map_window(&x11_windows[i], c);
        }
        break;
    }
    case X11_OP_UNMAP_WINDOW: {
        struct x11_window *w = x11_window_at(xw_u32(req + 4));
        if (w != NULL)
            x11_unmap_window(w);
        break;
    }
    case X11_OP_UNMAP_SUBWINDOWS: {
        uint32_t parent = xw_u32(req + 4);
        for (int i = 0; i < X11_MAX_WINDOWS; i++) {
            if (x11_windows[i].used && x11_windows[i].parent == parent)
                x11_unmap_window(&x11_windows[i]);
        }
        break;
    }
    default:
        break;
    }
}

static void dispatch_win_props(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_CONFIGURE_WINDOW: {
        struct x11_window *w = x11_window_at(xw_u32(req + 4));
        if (w != NULL) {
            uint32_t cmask = xw_u16(req + 8);
            if (!x11_configure_request_redirect(w, c, cmask, req + 12))
                x11_configure_window(w, cmask, req + 12);
        }
        break;
    }
    case X11_OP_CIRCULATE_WINDOW: {
        struct x11_window *w = x11_window_at(xw_u32(req + 4));
        if (w != NULL)
            x11_raise_window(w);
        break;
    }
    case X11_OP_GET_GEOMETRY: {
        uint32_t d = xw_u32(req + 4);
        struct x11_window *w = x11_window_at(d);
        struct x11_pixmap *pm = x11_pixmap_at(d);
        uint8_t rep[32];
        if (w == NULL && pm == NULL) {
            x11_send_error(c, X11_ERR_DRAWABLE, (uint16_t)seq, d, op, 0);
            break;
        }
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = w != NULL ? w->depth : pm->depth;
        xw_put32(rep + 8, X11_ROOT_WINDOW);
        if (w != NULL) {
            xw_put16(rep + 12, (uint16_t)w->x);
            xw_put16(rep + 14, (uint16_t)w->y);
            xw_put16(rep + 16, w->w);
            xw_put16(rep + 18, w->h);
            xw_put16(rep + 20, w->bw);
        } else {
            xw_put16(rep + 12, 0U);
            xw_put16(rep + 14, 0U);
            xw_put16(rep + 16, pm->w);
            xw_put16(rep + 18, pm->h);
            xw_put16(rep + 20, 0U);
        }
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_QUERY_TREE: {
        uint32_t win_id = xw_u32(req + 4);
        struct x11_window *w = x11_window_at(win_id);
        uint8_t rep[32 + X11_MAX_WINDOWS * 4];
        int n = 0;
        int off = 32;
        if (w == NULL) {
            x11_send_error(c, X11_ERR_WINDOW, (uint16_t)seq, win_id, op, 0);
            break;
        }
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        xw_put32(rep + 8, X11_ROOT_WINDOW);
        xw_put32(rep + 12, w->parent);
        for (int i = 0; i < X11_MAX_WINDOWS; i++) {
            if (x11_windows[i].used && x11_windows[i].parent == win_id) {
                xw_put32(rep + off, x11_windows[i].id);
                off += 4;
                n++;
            }
        }
        xw_put16(rep + 16, (uint16_t)n);
        xw_put32(rep + 4, (uint32_t)n);
        x11_send_reply(c, rep, (uint32_t)off);
        break;
    }
    default:
        break;
    }
}

static void dispatch_atom_names(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_INTERN_ATOM: {
        uint32_t n = xw_u16(req + 4);
        char name[64];
        uint32_t alen;
        uint8_t rep[32];
        if (n >= sizeof(name))
            n = sizeof(name) - 1U;
        if (8U + n > len)
            n = len > 8U ? len - 8U : 0U;
        memcpy(name, req + 8, n);
        name[n] = '\0';
        alen = x11_atom_intern(name, req[1] != 0U);
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        xw_put32(rep + 8, alen);
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_GET_ATOM_NAME: {
        const char *nm = x11_atom_name(xw_u32(req + 4));
        uint8_t rep[32 + 64];
        uint32_t n;
        if (nm == NULL) {
            x11_send_error(c, X11_ERR_ATOM, (uint16_t)seq, xw_u32(req + 4), op, 0);
            break;
        }
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        n = (uint32_t)strlen(nm);
        xw_put16(rep + 8, (uint16_t)n);
        memcpy(rep + 32, nm, n);
        xw_put32(rep + 4, xw_pad4(n) / 4U);
        x11_send_reply(c, rep, 32U + xw_pad4(n));
        break;
    }
    default:
        break;
    }
}

static void dispatch_atom_props(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_CHANGE_PROPERTY: {
        uint8_t mode = req[1];
        uint32_t win_id = xw_u32(req + 4);
        uint32_t prop = xw_u32(req + 8);
        uint32_t type = xw_u32(req + 12);
        uint8_t format = req[16];
        uint32_t nitems = xw_u32(req + 20);
        uint32_t nbytes = nitems * (format / 8U);
        if (24U + nbytes > len)
            nbytes = len > 24U ? len - 24U : 0U;
        struct x11_prop_set cps;
        cps.win_id = win_id;
        cps.atom = prop;
        cps.type = type;
        cps.format = format;
        cps.nbytes = nbytes;
        cps.data = req + 24;
        cps.mode = mode;
        cps.notify = 1;
        if (x11_set_property(&cps) < 0)
            x11_send_error(c, X11_ERR_WINDOW, (uint16_t)seq, win_id, op, 0);
        else if (prop == x11_atom_intern("_NET_WM_WINDOW_TYPE", 1))
            x11_wm_note_window_type(win_id);
        break;
    }
    case X11_OP_DELETE_PROPERTY:
        x11_delete_property(xw_u32(req + 4), xw_u32(req + 8), 1);
        if (xw_u32(req + 8) == x11_atom_intern("_NET_WM_WINDOW_TYPE", 1))
            x11_wm_note_window_type(xw_u32(req + 4));
        break;
    case X11_OP_GET_PROPERTY: {
        uint8_t del = req[1];
        uint32_t win_id = xw_u32(req + 4);
        uint32_t prop = xw_u32(req + 8);
        uint32_t req_type = xw_u32(req + 12);
        uint32_t long_off = xw_u32(req + 16);
        uint32_t long_len = xw_u32(req + 20);
        struct x11_prop *p = x11_find_prop(win_id, prop);
        uint32_t total;
        uint32_t copy_bytes;
        uint32_t off;
        uint32_t pad_bytes;
        uint8_t *rep;
        if (p == NULL || (req_type != 0U && p->type != req_type)) {
            uint8_t empty[32];
            memset(empty, 0, sizeof(empty));
            empty[0] = 1;
            x11_send_reply_raw(c, empty);
            if (del && p != NULL)
                x11_delete_property(win_id, prop, 1);
            break;
        }
        total = p->nbytes;
        off = long_off * 4U;
        if (off > total)
            off = total;
        copy_bytes = total - off;
        if (long_len != 0U && copy_bytes > long_len * 4U)
            copy_bytes = long_len * 4U;
        if (copy_bytes > 65536U)
            copy_bytes = 65536U;
        pad_bytes = xw_pad4(copy_bytes);
        rep = (uint8_t *)calloc(1U, 32U + pad_bytes);
        if (rep == NULL) {
            x11_send_error(c, X11_ERR_WINDOW, (uint16_t)seq, win_id, op, 0);
            break;
        }
        rep[0] = 1;
        rep[1] = p->format;
        xw_put32(rep + 8, p->type);
        xw_put32(rep + 12, total - off - copy_bytes);
        xw_put32(rep + 16, copy_bytes / (p->format / 8U));
        if (copy_bytes > 0U && p->data != NULL)
            memcpy(rep + 32, p->data + off, copy_bytes);
        xw_put32(rep + 4, pad_bytes / 4U);
        x11_send_reply(c, rep, 32U + pad_bytes);
        free(rep);
        if (del)
            x11_delete_property(win_id, prop, 1);
        break;
    }
    case X11_OP_LIST_PROPERTIES: {
        uint32_t win_id = xw_u32(req + 4);
        struct x11_window *w = x11_window_at(win_id);
        uint8_t rep[32 + X11_MAX_PROPS * 4];
        int n = 0;
        int off = 32;
        if (w == NULL) {
            x11_send_error(c, X11_ERR_WINDOW, (uint16_t)seq, win_id, op, 0);
            break;
        }
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        for (int i = 0; i < X11_MAX_PROPS; i++) {
            if (w->props[i].used) {
                xw_put32(rep + off, w->props[i].atom);
                off += 4;
                n++;
            }
        }
        xw_put32(rep + 4, (uint32_t)n);
        x11_send_reply(c, rep, (uint32_t)off);
        break;
    }
    default:
        break;
    }
}

static void send_event_request(int c, const uint8_t *req, uint32_t len)
{
    uint32_t dest = xw_u32(req + 4);
    uint32_t mask = xw_u32(req + 8);
    const uint8_t *ev = req + 12;
    struct x11_window *w;
    (void)c;
    if (len < 44U)
        return;
    if (dest == 1U)
        dest = x11_focus_window;
    if (dest == X11_ROOT_WINDOW) {
        if (ev[0] == X11_EV_CLIENT_MESSAGE) {
            uint32_t mtype = xw_u32(ev + 8);
            uint32_t state_atom = x11_atom_intern("_NET_WM_STATE", 0);
            if (mtype != 0U && mtype == state_atom && !x11_external_wm) {
                x11_wm_net_wm_state(xw_u32(ev + 4), xw_u32(ev + 12),
                                    xw_u32(ev + 16), xw_u32(ev + 20));
                return;
            }
        }
        for (int i = 0; i < X11_MAX_CLIENTS; i++) {
            if (x11_clients[i].used)
                emit_to_client(i, ev);
        }
        return;
    }
    w = x11_window_at(dest);
    if (w != NULL) {
        if (mask == 0U) {
            if (w->client >= 0)
                emit_to_client(w->client, ev);
        } else {
            for (int i = 0; i < X11_MAX_CLIENTS; i++) {
                if (x11_clients[i].used && (w->client_masks[i] & mask) != 0U)
                    emit_to_client(i, ev);
            }
        }
    }
}

static void dispatch_sel(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_SET_SELECTION_OWNER:
        x11_selection_set_owner(xw_u32(req + 8), xw_u32(req + 4));
        break;
    case X11_OP_GET_SELECTION_OWNER: {
        uint8_t rep[32];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        xw_put32(rep + 8, x11_selection_owner(xw_u32(req + 4)));
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_CONVERT_SELECTION:
        x11_selection_convert(xw_u32(req + 4), xw_u32(req + 8), xw_u32(req + 12),
                              xw_u32(req + 16), xw_u32(req + 20));
        break;
    case X11_OP_SEND_EVENT:
        send_event_request(c, req, len);
        break;
    default:
        break;
    }
}

static void dispatch_input(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_GRAB_POINTER: {
        uint8_t rep[32];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 0;
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_UNGRAB_POINTER:
    case X11_OP_GRAB_BUTTON:
    case X11_OP_UNGRAB_BUTTON:
    case X11_OP_CHANGE_ACTIVE_GRAB:
    case X11_OP_UNGRAB_KEYBOARD:
    case X11_OP_ALLOW_EVENTS:
    case X11_OP_GRAB_SERVER:
    case X11_OP_UNGRAB_SERVER:
        break;
    case X11_OP_GRAB_KEY:
        x11_grab_key(c, xw_u32(req + 4), req[10], xw_u16(req + 8));
        break;
    case X11_OP_UNGRAB_KEY:
        x11_ungrab_key(c, xw_u32(req + 4), req[1], xw_u16(req + 8));
        break;
    case X11_OP_GRAB_KEYBOARD: {
        uint8_t rep[32];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 0;
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_QUERY_POINTER: {
        struct x11_window *w = x11_window_at(xw_u32(req + 4));
        uint8_t rep[32];
        int ax = 0;
        int ay = 0;
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 1;
        xw_put32(rep + 8, X11_ROOT_WINDOW);
        xw_put16(rep + 16, (uint16_t)(int16_t)x11_pointer_x);
        xw_put16(rep + 18, (uint16_t)(int16_t)x11_pointer_y);
        if (w != NULL) {
            x11_window_abs_xy(w, &ax, &ay);
            xw_put16(rep + 20, (uint16_t)(int16_t)(x11_pointer_x - ax));
            xw_put16(rep + 22, (uint16_t)(int16_t)(x11_pointer_y - ay));
        }
        xw_put16(rep + 24, (uint16_t)((x11_buttons & 7U) | x11_mod_state));
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_GET_MOTION_EVENTS: {
        uint8_t rep[32];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_TRANSLATE_COORDS: {
        struct x11_window *src = x11_window_at(xw_u32(req + 4));
        struct x11_window *dst = x11_window_at(xw_u32(req + 8));
        int sx = xw_i16(req + 12);
        int sy = xw_i16(req + 14);
        int sax = 0;
        int say = 0;
        int dax = 0;
        int day = 0;
        uint8_t rep[32];
        if (src != NULL) x11_window_abs_xy(src, &sax, &say);
        if (dst != NULL) x11_window_abs_xy(dst, &dax, &day);
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 1;
        xw_put16(rep + 12, (uint16_t)(int16_t)(sax + sx - dax));
        xw_put16(rep + 14, (uint16_t)(int16_t)(say + sy - day));
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_WARP_POINTER: {
        uint32_t dest = xw_u32(req + 4);
        struct x11_window *w = x11_window_at(dest);
        int ax = 0;
        int ay = 0;
        int px = xw_i16(req + 20);
        int py = xw_i16(req + 22);
        if (w != NULL) {
            x11_window_abs_xy(w, &ax, &ay);
            px += ax;
            py += ay;
        } else {
            px = xw_i16(req + 24);
            py = xw_i16(req + 26);
        }
        if (px < 0) px = 0;
        if (py < 0) py = 0;
        if (px >= (int)x11_screen_width) px = (int)x11_screen_width - 1;
        if (py >= (int)x11_screen_height) py = (int)x11_screen_height - 1;
        x11_pointer_x = px;
        x11_pointer_y = py;
        x11_mark_dirty();
        break;
    }
    case X11_OP_SET_INPUT_FOCUS: {
        uint32_t fw = xw_u32(req + 4);
        if (fw == 0U || fw == 1U)
            x11_focus_set(0U, 1);
        else if (x11_window_at(fw) != NULL)
            x11_focus_set(fw, 1);
        break;
    }
    case X11_OP_GET_INPUT_FOCUS: {
        uint8_t rep[32];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 0;
        xw_put32(rep + 8, x11_focus_window);
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_QUERY_KEYMAP: {
        uint8_t rep[40];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        xw_put32(rep + 4, 2U);
        x11_send_reply(c, rep, 40U);
        break;
    }
    default:
        break;
    }
}

static void dispatch_res(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_OPEN_FONT:
    case X11_OP_CLOSE_FONT:
    case X11_OP_CREATE_PIXMAP: {
        uint32_t pid = xw_u32(req + 4);
        uint16_t pw = xw_u16(req + 12);
        uint16_t ph = xw_u16(req + 14);
        int slot = find_or_alloc_pixmap(pid, c);
        int mm = 0;
        if (slot < 0) {
            x11_send_error(c, X11_ERR_ALLOC, (uint16_t)seq, pid, op, 0);
            break;
        }
        memset(&x11_pixmaps[slot], 0, sizeof(x11_pixmaps[slot]));
        x11_pixmaps[slot].used = 1;
        x11_pixmaps[slot].id = pid;
        x11_pixmaps[slot].client = c;
        x11_pixmaps[slot].w = pw;
        x11_pixmaps[slot].h = ph;
        x11_pixmaps[slot].depth = req[1] ? req[1] : 24U;
        x11_pixmaps[slot].pixels = x11_alloc_pixels(pw, ph, &mm);
        x11_pixmaps[slot].pixels_mmapped = mm;
        break;
    }
    case X11_OP_FREE_PIXMAP: {
        struct x11_pixmap *pm = x11_pixmap_at(xw_u32(req + 4));
        if (pm != NULL) {
            if (pm->pixels != NULL)
                x11_free_pixels(pm->pixels, pm->w, pm->h, pm->pixels_mmapped);
            pm->used = 0;
        }
        break;
    }
    case X11_OP_CREATE_GC: {
        uint32_t gid = xw_u32(req + 4);
        int slot = find_or_alloc_gc(gid, c);
        if (slot < 0) {
            x11_send_error(c, X11_ERR_ALLOC, (uint16_t)seq, gid, op, 0);
            break;
        }
        memset(&x11_gcs[slot], 0, sizeof(x11_gcs[slot]));
        x11_gcs[slot].used = 1;
        x11_gcs[slot].id = gid;
        x11_gcs[slot].client = c;
        gc_apply_defaults(&x11_gcs[slot]);
        gc_parse_values(&x11_gcs[slot], xw_u32(req + 12), req + 16);
        break;
    }
    case X11_OP_CHANGE_GC: {
        struct x11_gc *g = x11_gc_at(xw_u32(req + 4));
        if (g != NULL)
            gc_parse_values(g, xw_u32(req + 8), req + 12);
        break;
    }
    case X11_OP_COPY_GC: {
        struct x11_gc *src = x11_gc_at(xw_u32(req + 4));
        struct x11_gc *dst = x11_gc_at(xw_u32(req + 8));
        if (src != NULL && dst != NULL)
            gc_parse_values(dst, xw_u32(req + 12), req + 16);
        break;
    }
    case X11_OP_SET_DASHES:
    case X11_OP_SET_CLIP_RECTANGLES:
        break;
    case X11_OP_FREE_GC: {
        struct x11_gc *g = x11_gc_at(xw_u32(req + 4));
        if (g != NULL)
            g->used = 0;
        break;
    }
    default:
        break;
    }
}

static int hex_val(char ch)
{
    if (ch >= '0' && ch <= '9')
        return ch - '0';
    if (ch >= 'a' && ch <= 'f')
        return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F')
        return ch - 'A' + 10;
    return 0;
}

static void parse_hex_color(const char *name, uint32_t n, uint16_t *r, uint16_t *g, uint16_t *b)
{
    unsigned int hex = 0;
    if (name[0] != '#' || n < 4U)
        return;
    for (uint32_t i = 1U; i < n && i < 7U; i++)
        hex = hex * 16U + (unsigned int)hex_val(name[i]);
    if (n == 7U) {
        *r = (uint16_t)(((hex >> 16) & 0xffU) * 257U);
        *g = (uint16_t)(((hex >> 8) & 0xffU) * 257U);
        *b = (uint16_t)((hex & 0xffU) * 257U);
    } else {
        *r = (uint16_t)(((hex >> 8) & 0xfU) * 4369U);
        *g = (uint16_t)(((hex >> 4) & 0xfU) * 4369U);
        *b = (uint16_t)((hex & 0xfU) * 4369U);
    }
}

static void parse_named_color(const char *name, uint16_t *r, uint16_t *g, uint16_t *b)
{
    if (strcmp(name, "white") == 0) {
        *r = 0xffffU;
        *g = 0xffffU;
        *b = 0xffffU;
    } else if (strcmp(name, "black") == 0) {
        *r = 0;
        *g = 0;
        *b = 0;
    } else if (strcmp(name, "red") == 0) {
        *r = 0xffffU;
    } else if (strcmp(name, "green") == 0) {
        *g = 0xffffU;
    } else if (strcmp(name, "blue") == 0) {
        *b = 0xffffU;
    }
}

static void handle_lookup_color(int c, const uint8_t *req, uint32_t len)
{
    uint32_t n = xw_u16(req + 8);
    char name[32];
    uint16_t r = 0;
    uint16_t g = 0;
    uint16_t b = 0;
    uint8_t rep[32];
    if (n >= sizeof(name)) n = sizeof(name) - 1U;
    if (12U + n > len) n = len > 12U ? len - 12U : 0U;
    memcpy(name, req + 12, n);
    name[n] = '\0';
    if (name[0] == '#')
        parse_hex_color(name, n, &r, &g, &b);
    else
        parse_named_color(name, &r, &g, &b);
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    xw_put16(rep + 8, r);
    xw_put16(rep + 10, g);
    xw_put16(rep + 12, b);
    xw_put16(rep + 16, r);
    xw_put16(rep + 18, g);
    xw_put16(rep + 20, b);
    x11_send_reply_raw(c, rep);
}

static void find_extension(const char *name, uint8_t *present, uint8_t *major,
                           uint8_t *ev, uint8_t *err)
{
    if (strcmp(name, "SHAPE") == 0) {
        *present = 1; *major = X11_EXT_SHAPE_OPCODE;
        *ev = X11_EXT_SHAPE_EVENT_BASE; *err = X11_EXT_SHAPE_ERROR_BASE;
    } else if (strcmp(name, "RANDR") == 0) {
        *present = 1; *major = X11_EXT_RANDR_OPCODE;
        *ev = X11_EXT_RANDR_EVENT_BASE; *err = X11_EXT_RANDR_ERROR_BASE;
    } else if (strcmp(name, "RENDER") == 0) {
        *present = 1; *major = X11_EXT_RENDER_OPCODE;
        *ev = X11_EXT_RENDER_EVENT_BASE; *err = X11_EXT_RENDER_ERROR_BASE;
    }
}

static void handle_query_extension(int c, const uint8_t *req, uint32_t len)
{
    uint32_t n = xw_u16(req + 4);
    char name[32];
    uint8_t rep[32];
    uint8_t present = 0;
    uint8_t major = 0;
    uint8_t ev = 0;
    uint8_t err = 0;
    if (n >= sizeof(name)) n = sizeof(name) - 1U;
    if (8U + n > len) n = len > 8U ? len - 8U : 0U;
    memcpy(name, req + 8, n);
    name[n] = '\0';
    find_extension(name, &present, &major, &ev, &err);
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    rep[1] = present;
    rep[8] = major;
    rep[9] = ev;
    rep[10] = err;
    x11_send_reply_raw(c, rep);
}

static void handle_list_extensions(int c)
{
    static const char *const exts[] = { "SHAPE", "RANDR", "RENDER" };
    uint8_t rep[64];
    uint32_t off = 32U;
    memset(rep, 0, sizeof(rep));
    rep[0] = 1;
    rep[1] = 3U;
    for (uint32_t i = 0; i < 3U; i++) {
        uint32_t n = (uint32_t)strlen(exts[i]);
        rep[off++] = (uint8_t)n;
        memcpy(rep + off, exts[i], n);
        off += xw_pad4(n);
    }
    xw_put32(rep + 4, (off - 32U) / 4U);
    x11_send_reply(c, rep, off);
}

static void dispatch_misc_a(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_FREE_COLORMAP:
    case X11_OP_FREE_COLORS:
        break;
    case X11_OP_ALLOC_COLOR: {
        uint16_t r = xw_u16(req + 8);
        uint16_t g = xw_u16(req + 10);
        uint16_t b = xw_u16(req + 12);
        uint8_t rep[32];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        xw_put16(rep + 8, r);
        xw_put16(rep + 10, g);
        xw_put16(rep + 12, b);
        xw_put32(rep + 16, 0xff000000U | ((uint32_t)(r >> 8) << 16) |
                            ((uint32_t)(g >> 8) << 8) | (uint32_t)(b >> 8));
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_ALLOC_NAMED_COLOR:
    case X11_OP_LOOKUP_COLOR:
        handle_lookup_color(c, req, len);
        break;
    case X11_OP_QUERY_EXTENSION:
        handle_query_extension(c, req, len);
        break;
    case X11_OP_LIST_EXTENSIONS:
        handle_list_extensions(c);
        break;
    default:
        break;
    }
}

static void dispatch_misc_b(int c, const uint8_t *req, uint32_t len, uint8_t op, uint32_t seq)
{
    (void)len;
    (void)seq;
    switch (op) {
    case X11_OP_NO_OPERATION:
    case X11_OP_BELL:
    case X11_OP_SET_CLOSE_DOWN_MODE:
        break;
    case X11_OP_KILL_CLIENT:
        break;
    case X11_OP_SET_POINTER_MAP: {
        uint8_t rep[32];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 0;
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_GET_POINTER_MAP: {
        uint8_t rep[32 + 4];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 3;
        rep[32] = 1;
        rep[33] = 2;
        rep[34] = 3;
        xw_put32(rep + 4, 1U);
        x11_send_reply(c, rep, 36U);
        break;
    }
    case X11_OP_SET_MODIFIER_MAP: {
        uint8_t rep[32];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 0;
        x11_send_reply_raw(c, rep);
        break;
    }
    case X11_OP_GET_KEYBOARD_MAP: {
        uint8_t first = req[4];
        uint8_t count = req[5];
        uint8_t rep[32 + 256 * 8];
        if (first < 8U)
            first = 8U;
        if (count == 0U)
            count = 1U;
        if ((uint32_t)first + (uint32_t)count > 256U)
            count = (uint8_t)(256U - (uint32_t)first);
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 2U;
        xw_put32(rep + 4, (uint32_t)count * 2U);
        for (uint32_t i = 0; i < (uint32_t)count; i++) {
            uint32_t kc = (uint32_t)first + i;
            xw_put32(rep + 32U + i * 8U,
                     x11_keycode_to_keysym((uint8_t)kc, 0U));
            xw_put32(rep + 32U + i * 8U + 4U,
                     x11_keycode_to_keysym((uint8_t)kc, X11_STATE_SHIFT));
        }
        x11_send_reply(c, rep, 32U + (uint32_t)count * 8U);
        break;
    }
    case X11_OP_GET_MODIFIER_MAP: {
        uint8_t rep[48];
        memset(rep, 0, sizeof(rep));
        rep[0] = 1;
        rep[1] = 2U;
        xw_put32(rep + 4, 4U);
        rep[32] = 50U;
        rep[33] = 62U;
        rep[34] = 66U;
        rep[36] = 37U;
        rep[37] = 105U;
        rep[38] = 64U;
        rep[39] = 108U;
        x11_send_reply(c, rep, 48U);
        break;
    }
    default:
        break;
    }
}

static void dispatch_extension(int c, const uint8_t *req, uint32_t len,
                                uint8_t op, uint32_t seq)
{
    if (op == X11_EXT_SHAPE_OPCODE)
        handle_shape_req(c, req, len);
    else if (op == X11_EXT_RANDR_OPCODE)
        handle_randr_req(c, req, len);
    else if (op == X11_EXT_RENDER_OPCODE)
        handle_render_req(c, req, len);
    else
        x11_send_error(c, X11_ERR_REQUEST, (uint16_t)seq, len, op, 0);
}

static void handle_request(int c, const uint8_t *req, uint32_t len)
{
    uint8_t op = req[0];
    uint32_t seq;

    x11_clients[c].seq++;
    seq = x11_clients[c].seq;
    if (op >= 1 && op <= 4)
        dispatch_win_create(c, req, len, op, seq);
    else if (op >= 5 && op <= 7)
        dispatch_win_change(c, req, len, op, seq);
    else if (op >= 8 && op <= 11)
        dispatch_win_mapops(c, req, len, op, seq);
    else if (op >= 12 && op <= 15)
        dispatch_win_props(c, req, len, op, seq);
    else if (op >= 16 && op <= 17)
        dispatch_atom_names(c, req, len, op, seq);
    else if (op >= 18 && op <= 21)
        dispatch_atom_props(c, req, len, op, seq);
    else if (op >= 22 && op <= 25)
        dispatch_sel(c, req, len, op, seq);
    else if (op >= 26 && op <= 44)
        dispatch_input(c, req, len, op, seq);
    else if (op >= 45 && op <= 60)
        dispatch_res(c, req, len, op, seq);
    else if (op >= 61 && op <= 77)
        handle_draw_request(c, req, len);
    else if (op >= 78 && op <= 99)
        dispatch_misc_a(c, req, len, op, seq);
    else if (op >= 100 && op <= 127)
        dispatch_misc_b(c, req, len, op, seq);
    else
        dispatch_extension(c, req, len, op, seq);
}

/* ---------- connection buffer handling ---------- */

static void client_consume(int c, uint32_t n)
{
    struct x11_client *cl = &x11_clients[c];
    if (n >= cl->inlen) {
        cl->inlen = 0;
        return;
    }
    memmove(cl->inbuf, cl->inbuf + n, cl->inlen - n);
    cl->inlen -= n;
}

static int client_append(int c, const uint8_t *data, uint32_t n)
{
    struct x11_client *cl = &x11_clients[c];
    if (cl->inlen + n > cl->incap) {
        uint32_t ncap = cl->incap ? cl->incap : 8192U;
        uint8_t *nb;
        while (ncap < cl->inlen + n)
            ncap *= 2U;
        if (ncap > 262144U)
            return -1;
        nb = (uint8_t *)realloc(cl->inbuf, ncap);
        if (nb == NULL)
            return -1;
        cl->inbuf = nb;
        cl->incap = ncap;
    }
    memcpy(cl->inbuf + cl->inlen, data, n);
    cl->inlen += n;
    return 0;
}

static int client_finish_setup(int c, struct x11_client *cl)
{
    uint32_t nlen;
    uint32_t dlen;
    uint32_t total;
    uint8_t order;

    if (cl->inlen < 12U)
        return 1;
    order = cl->inbuf[0];
    if (order != 0x6cU && order != 0x42U) {
        x11_drop_client(c);
        return -1;
    }
    if (order == 0x42U) {
        send_setup_failure(c, "Big-endian clients are not supported");
        x11_drop_client(c);
        return -1;
    }
    nlen = xw_u16(cl->inbuf + 6);
    dlen = xw_u16(cl->inbuf + 8);
    total = 12U + xw_pad4(nlen) + xw_pad4(dlen);
    if (cl->inlen < total)
        return 1;
    cl->setup_done = 1;
    cl->seq = 0;
    client_consume(c, total);
    send_setup_success(c);
    return 0;
}

static int client_process_request(int c, struct x11_client *cl)
{
    uint32_t rlen;
    if (cl->inlen < 4U)
        return 1;
    rlen = (uint32_t)xw_u16(cl->inbuf + 2) * 4U;
    if (rlen < 4U || rlen > 262144U) {
        x11_drop_client(c);
        return -1;
    }
    if (cl->inlen < rlen)
        return 1;
    handle_request(c, cl->inbuf, rlen);
    client_consume(c, rlen);
    return 0;
}

static void process_client_buffer(int c)
{
    struct x11_client *cl = &x11_clients[c];
    for (;;) {
        int rc;
        if (!cl->setup_done) {
            rc = client_finish_setup(c, cl);
            if (rc != 0)
                return;
            continue;
        }
        rc = client_process_request(c, cl);
        if (rc != 0)
            return;
    }
}

static void client_readable(int c)
{
    uint8_t tmp[2048];
    for (;;) {
        struct v7_sock_req req;
        int n;
        memset(&req, 0, sizeof(req));
        req.op = V7_SOCKOP_RECV;
        req.a0 = x11_clients[c].fd;
        req.a1 = (int32_t)sizeof(tmp);
        req.buf = tmp;
        n = v7_socketcall(&req);
        if (n < 0) {
            if (v7_errno == X11_EAGAIN)
                return;
            break;
        }
        if (n == 0)
            break;
        if (client_append(c, tmp, (uint32_t)n) < 0) {
            x11_drop_client(c);
            return;
        }
        process_client_buffer(c);
        if (!x11_clients[c].used)
            return;
        if (x11_clients[c].out_overflow) {
            x11_drop_client(c);
            return;
        }
        if (n < (int)sizeof(tmp))
            return;
    }
    if (x11_clients[c].inlen > 0U)
        process_client_buffer(c);
    if (x11_clients[c].used)
        x11_drop_client(c);
}

/* ---------- main ---------- */

static void init_root_window(void)
{
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        if (!x11_windows[i].used) {
            struct x11_window *r = &x11_windows[i];
            memset(r, 0, sizeof(*r));
            r->used = 1;
            r->id = X11_ROOT_WINDOW;
            r->client = -1;
            r->is_root = 1;
            r->parent = 0U;
            r->w = (uint16_t)x11_screen_width;
            r->h = (uint16_t)x11_screen_height;
            r->depth = 24U;
            r->mapped = 1;
            r->workspace = 1;
            r->z = 0;
            return;
        }
    }
}

static int server_listen_socket(void)
{
    struct v7_sock_req sreq;
    int srv_fd;

    v7_unlink(X11_SOCK_PATH);
    memset(&sreq, 0, sizeof(sreq));
    sreq.op = V7_SOCKOP_SOCKET;
    sreq.a0 = V7_AF_UNIX;
    sreq.a1 = V7_SOCK_STREAM;
    srv_fd = v7_socketcall(&sreq);
    if (srv_fd < 0) {
        printf("FAIL Xorg: socket failed\n");
        return -1;
    }
    memset(&sreq, 0, sizeof(sreq));
    sreq.op = V7_SOCKOP_BIND;
    sreq.a0 = srv_fd;
    strncpy(sreq.path, X11_SOCK_PATH, sizeof(sreq.path) - 1U);
    if (v7_socketcall(&sreq) < 0) {
        printf("FAIL Xorg: bind failed\n");
        return -1;
    }
    memset(&sreq, 0, sizeof(sreq));
    sreq.op = V7_SOCKOP_LISTEN;
    sreq.a0 = srv_fd;
    sreq.a1 = 8;
    if (v7_socketcall(&sreq) < 0) {
        printf("FAIL Xorg: listen failed\n");
        return -1;
    }
    server_sock_set_nonblock(srv_fd);
    return srv_fd;
}

static void accept_new_client(int srv_fd)
{
    struct v7_sock_req areq;
    int cfd;
    memset(&areq, 0, sizeof(areq));
    areq.op = V7_SOCKOP_ACCEPT;
    areq.a0 = srv_fd;
    cfd = v7_socketcall(&areq);
    if (cfd < 0)
        return;
    for (int i = 0; i < X11_MAX_CLIENTS; i++) {
        if (!x11_clients[i].used) {
            memset(&x11_clients[i], 0, sizeof(x11_clients[i]));
            x11_clients[i].used = 1;
            x11_clients[i].fd = cfd;
            x11_clients[i].resource_base = 0x10000000U + (uint32_t)i * 0x00200000U;
            x11_clients[i].resource_mask = X11_ID_MASK;
            server_sock_set_nonblock(cfd);
            return;
        }
    }
    v7_close(cfd);
}

static void build_poll_set(int srv_fd, struct v7_pollfd *pfds,
                           int *map_idx, uint32_t *nfds)
{
    *nfds = 0;
    pfds[0].fd = srv_fd;
    pfds[0].events = V7_POLLIN;
    pfds[0].revents = 0;
    map_idx[0] = -1;
    *nfds = 1;
    for (int i = 0; i < X11_MAX_CLIENTS; i++) {
        if (x11_clients[i].used) {
            pfds[*nfds].fd = x11_clients[i].fd;
            pfds[*nfds].events = (int16_t)(V7_POLLIN |
                (x11_clients[i].outlen > 0U ? V7_POLLOUT : 0));
            pfds[*nfds].revents = 0;
            map_idx[*nfds] = i;
            (*nfds)++;
        }
    }
}

static void handle_poll_events(int srv_fd, struct v7_pollfd *pfds,
                               int *map_idx, uint32_t nfds)
{
    if ((pfds[0].revents & V7_POLLIN) != 0)
        accept_new_client(srv_fd);
    for (uint32_t i = 1; i < nfds; i++) {
        if (pfds[i].revents & (V7_POLLIN | V7_POLLHUP | V7_POLLERR)) {
            int c = map_idx[i];
            if (x11_clients[c].used)
                client_readable(c);
        }
    }
}

static void flush_clients(void)
{
    for (int i = 0; i < X11_MAX_CLIENTS; i++) {
        if (!x11_clients[i].used)
            continue;
        client_flush(i);
        if (x11_clients[i].used && x11_clients[i].out_overflow)
            x11_drop_client(i);
    }
}

static void server_tick(int srv_fd)
{
    int ready;
    struct v7_pollfd pfds[X11_MAX_CLIENTS + 1];
    int map_idx[X11_MAX_CLIENTS + 1];
    static uint32_t panel_clock_sec = ~0U;
    uint32_t nfds = 0;

    flush_clients();
    build_poll_set(srv_fd, pfds, map_idx, &nfds);
    ready = v7_poll(pfds, nfds, 0);
    if (ready > 0)
        handle_poll_events(srv_fd, pfds, map_idx, nfds);
    flush_clients();
    x11_input_poll();
    if (!x11_external_wm && x11_time_now != panel_clock_sec) {
        panel_clock_sec = x11_time_now;
        x11_mark_dirty();
    }
    if (x11_dirty)
        x11_render_all();
    /* Keep client reads non-blocking and nap on the fd-free timer so the
     * PS/2 input poll keeps running even when a client stalls. */
    if (!x11_dirty)
        v7_poll(NULL, 0U, 5);
}

int x11_server_main(void)
{
    int srv_fd;

    signal(SIGPIPE, SIG_IGN);
    atoms_init();
    for (int i = 0; i < X11_MAX_CLIENTS; i++) {
        memset(&x11_clients[i], 0, sizeof(x11_clients[i]));
        x11_clients[i].fd = -1;
    }
    if (x11_fb_init() < 0)
        return 1;
    init_root_window();
    x11_time_now = x11_now_sec();
    srv_fd = server_listen_socket();
    if (srv_fd < 0)
        return 1;
    x11_render_all();
    printf("REUNIX_XORG_READY %ux%ux32\n", x11_screen_width, x11_screen_height);
    printf("REUNIX_X11_SERVER X11 %u.%u extensions SHAPE=1.1 RANDR=1.2 RENDER=0.11\n",
           X11_PROTO_MAJOR, X11_PROTO_MINOR);
    fflush(stdout);
    for (;;)
        server_tick(srv_fd);
}
