/* ReUnix project code; not part of original Research Unix V7.
 * Window tree, built-in ICCCM-style window manager (decorations, focus,
 * stacking, workspaces, move/resize, close button) and PS/2 input translation
 * for the ReUnix X11 display server. */

#include "x11_internal.h"

static uint32_t z_counter = 10U;
static uint32_t frame_id_counter = 0U;
static int drag_mode = 0;
static uint32_t drag_frame_id = 0U;
static uint32_t button_target = 0U;
static uint32_t hover_window = 0U;
static int drag_off_x = 0;
static int drag_off_y = 0;
static int32_t drag_last_x = 0;
static int32_t drag_last_y = 0;
static uint32_t mouse_prev_buttons = 0U;

int x11_external_wm = 0;

void x11_update_external_wm(void)
{
    struct x11_window *root = x11_window_at(X11_ROOT_WINDOW);
    int i;

    x11_external_wm = 0;
    if (root == NULL)
        return;
    for (i = 0; i < X11_MAX_CLIENTS; i++) {
        if (x11_clients[i].used &&
            (root->client_masks[i] & X11_MASK_SUBSTRUCTURE_REDIRECT) != 0U) {
            x11_external_wm = 1;
            return;
        }
    }
}

uint32_t x11_now_sec(void)
{
    static uint32_t base = 0U;
    int32_t t = v7_time(NULL);

    if (t <= 0)
        return 0U;
    if (base == 0U)
        base = (uint32_t)t;
    return (uint32_t)t - base;
}

static void sock_send_all(int fd, const void *buf, uint32_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    uint32_t off = 0;
    while (off < len) {
        struct v7_sock_req req;
        int n;
        memset(&req, 0, sizeof(req));
        req.op = V7_SOCKOP_SEND;
        req.a0 = fd;
        req.a1 = (int32_t)(len - off);
        req.buf = (void *)(p + off); /* NOSONAR: kernel socket ABI takes void* */
        n = v7_socketcall(&req);
        if (n <= 0) {
            return;
        }
        off += (uint32_t)n;
    }
}

void x11_send_event_to_client(int client, const uint8_t ev[32])
{
    if (client < 0 || client >= X11_MAX_CLIENTS ||
        !x11_clients[client].used || x11_clients[client].fd < 0) {
        return;
    }
    sock_send_all(x11_clients[client].fd, ev, 32U);
}

int x11_other_client_mask(const struct x11_window *w, uint32_t mask, int requester)
{
    if (w == NULL)
        return 0;
    for (int i = 0; i < X11_MAX_CLIENTS; i++) {
        if (i == requester)
            continue;
        if (x11_clients[i].used && x11_clients[i].setup_done &&
            (w->client_masks[i] & mask) != 0U)
            return 1;
    }
    return 0;
}

void x11_emit_event_except(uint32_t win_id, const uint8_t ev[32], uint32_t mask,
                           int except_client)
{
    struct x11_window *w;
    uint8_t out[32];
    if (win_id == X11_ROOT_WINDOW)
        w = x11_window_at(X11_ROOT_WINDOW);
    else
        w = x11_window_at(win_id);
    if (w == NULL)
        return;
    if (mask == 0U) {
        if (win_id != X11_ROOT_WINDOW && w->client >= 0 &&
            w->client < X11_MAX_CLIENTS && w->client != except_client) {
            memcpy(out, ev, 32);
            xw_put16(out + 2, (uint16_t)x11_clients[w->client].seq);
            x11_send_event_to_client(w->client, out);
        }
        return;
    }
    for (int i = 0; i < X11_MAX_CLIENTS; i++) {
        if (i == except_client)
            continue;
        if (!x11_clients[i].used || !x11_clients[i].setup_done)
            continue;
        if ((w->client_masks[i] & mask) == 0U)
            continue;
        memcpy(out, ev, 32);
        xw_put16(out + 2, (uint16_t)x11_clients[i].seq);
        x11_send_event_to_client(i, out);
    }
}

void x11_emit_event(uint32_t win_id, const uint8_t ev[32], uint32_t mask)
{
    x11_emit_event_except(win_id, ev, mask, -1);
}

void x11_send_error(int client, uint8_t code, uint16_t seq, uint32_t bad_value,
                    uint8_t major, uint16_t minor)
{
    uint8_t ev[32];
    if (client < 0 || client >= X11_MAX_CLIENTS || !x11_clients[client].used)
        return;
    memset(ev, 0, sizeof(ev));
    ev[0] = 0U;
    ev[1] = code;
    xw_put16(ev + 2, seq);
    xw_put32(ev + 4, bad_value);
    xw_put16(ev + 8, minor);
    ev[10] = major;
    x11_send_event_to_client(client, ev);
}

static struct x11_window *alloc_window_slot(void)
{
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        if (!x11_windows[i].used) {
            memset(&x11_windows[i], 0, sizeof(x11_windows[i]));
            x11_windows[i].used = 1;
            x11_windows[i].client = -1;
            return &x11_windows[i];
        }
    }
    return NULL;
}

static uint32_t alloc_internal_id(void)
{
    for (;;) {
        uint32_t id = 0x00f00000U + (++frame_id_counter);
        if (x11_window_at(id) == NULL)
            return id;
    }
}

int x11_window_abs_xy(const struct x11_window *w, int *ax, int *ay)
{
    int x = 0;
    int y = 0;
    const struct x11_window *cur = w;
    int guard = 0;
    while (cur != NULL && !cur->is_root && guard < 16) {
        guard++;
        x += cur->x;
        y += cur->y;
        if (cur->parent == X11_ROOT_WINDOW)
            break;
        cur = x11_window_at(cur->parent);
    }
    if (ax != NULL) *ax = x;
    if (ay != NULL) *ay = y;
    return 0;
}

int x11_client_area_origin(struct x11_window *w, int *ox, int *oy)
{
    return x11_window_abs_xy(w, ox, oy);
}

static void resize_pixels(struct x11_window *w, uint16_t nw, uint16_t nh)
{
    uint32_t *np = NULL;
    int mm = 0;
    uint32_t minw;
    uint32_t minh;
    if (nw == w->w && nh == w->h)
        return;
    if (nw > 0U && nh > 0U)
        np = x11_alloc_pixels(nw, nh, &mm);
    if (np != NULL) {
        if (w->pixels != NULL && w->w > 0U && w->h > 0U) {
            minw = nw < w->w ? nw : w->w;
            minh = nh < w->h ? nh : w->h;
            for (int y = 0U; y < minh; y++)
                memcpy(np + y * nw, w->pixels + y * w->w, minw * 4U);
        }
        x11_fill_rect_px(x11_surface_make(np, nw, nh), 0, 0, (int)nw, (int)nh,
                         w->has_bg ? w->bg_pixel : 0x00161b22U);
    }
    if (w->pixels != NULL)
        x11_free_pixels(w->pixels, w->w, w->h, w->pixels_mmapped);
    w->pixels = np;
    w->pixels_mmapped = mm;
    w->w = nw;
    w->h = nh;
    x11_mark_dirty();
}

static int parse_cw_values(struct x11_window *w, int client, uint32_t mask,
                           const uint8_t *v, uint32_t avail, uint32_t *off_out)
{
    uint32_t off = 0;
#define NEED(n) do { if (off + (n) > avail) return -1; } while (0)
    if (mask & X11_CW_BACK_PIXMAP) { NEED(4); off += 4; }
    if (mask & X11_CW_BACK_PIXEL) {
        NEED(4);
        w->bg_pixel = xw_u32(v + off);
        w->has_bg = 1;
        off += 4;
    }
    if (mask & X11_CW_BORDER_PIXMAP) { NEED(4); off += 4; }
    if (mask & X11_CW_BORDER_PIXEL) {
        NEED(4);
        w->border_pixel = xw_u32(v + off);
        off += 4;
    }
    if (mask & X11_CW_BIT_GRAVITY) { NEED(4); off += 4; }
    if (mask & X11_CW_WIN_GRAVITY) { NEED(4); off += 4; }
    if (mask & X11_CW_BACKING_STORE) { NEED(4); off += 4; }
    if (mask & X11_CW_BACKING_PLANES) { NEED(4); off += 4; }
    if (mask & X11_CW_BACKING_PIXEL) { NEED(4); off += 4; }
    if (mask & X11_CW_OVERRIDE_REDIRECT) {
        NEED(4);
        w->override_redirect = xw_u32(v + off) != 0U;
        off += 4;
    }
    if (mask & X11_CW_SAVE_UNDER) { NEED(4); off += 4; }
    if (mask & X11_CW_EVENT_MASK) {
        uint32_t em;
        NEED(4);
        em = xw_u32(v + off);
        if (client >= 0 && client < X11_MAX_CLIENTS)
            w->client_masks[client] = em;
        w->event_mask |= em;
        w->all_event_mask |= em;
        if (w->is_root)
            x11_update_external_wm();
        off += 4;
    }
    if (mask & X11_CW_DONT_PROPAGATE) {
        NEED(4);
        w->do_not_propagate = xw_u32(v + off);
        off += 4;
    }
    if (mask & X11_CW_COLORMAP) {
        NEED(4);
        w->colormap = xw_u32(v + off);
        off += 4;
    }
    if (mask & X11_CW_CURSOR) { NEED(4); off += 4; }
#undef NEED
    if (off_out != NULL)
        *off_out = off;
    return 0;
}

int x11_apply_window_attrs(struct x11_window *w, int client, uint32_t mask,
                           const uint8_t *values)
{
    uint32_t old_bg = w->bg_pixel;
    int old_has = w->has_bg;
    if (parse_cw_values(w, client, mask, values, 128U, NULL) < 0)
        return -1;
    if (w->pixels != NULL && w->has_bg &&
        (mask & X11_CW_BACK_PIXEL) && (!old_has || old_bg != w->bg_pixel)) {
        x11_fill_rect_px(x11_surface_make(w->pixels, w->w, w->h), 0, 0,
                         (int)w->w, (int)w->h, w->bg_pixel);
    }
    x11_mark_dirty();
    return 0;
}

static int window_is_dock(const struct x11_window *w)
{
    uint32_t type_atom;
    uint32_t dock_atom;
    struct x11_prop *p;

    if (w == NULL)
        return 0;
    type_atom = x11_atom_intern("_NET_WM_WINDOW_TYPE", 1);
    dock_atom = x11_atom_intern("_NET_WM_WINDOW_TYPE_DOCK", 1);
    if (type_atom == 0U || dock_atom == 0U)
        return 0;
    p = x11_find_prop(w->id, type_atom);
    if (p == NULL || p->format != 32U || p->nbytes < 4U)
        return 0;
    for (uint32_t k = 0; k + 4U <= p->nbytes; k += 4U) {
        if (xw_u32(p->data + k) == dock_atom)
            return 1;
    }
    return 0;
}

int x11_dock_window_mapped(void)
{
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *w = &x11_windows[i];
        if (w->used && w->mapped && !w->is_root && !w->is_frame &&
            window_is_dock(w))
            return 1;
    }
    return 0;
}

/* The built-in WM frames top-level windows when no external WM is running.
 * A dock (mate-panel) must stay undecorated and unmanaged so an external WM
 * that starts later sees a plain root child. */
static void drop_server_frame(struct x11_window *cw)
{
    struct x11_window *fr;
    if (cw == NULL || cw->frame_id == 0U)
        return;
    fr = x11_window_at(cw->frame_id);
    if (fr == NULL || fr->client >= 0)
        return;
    cw->x = fr->x;
    cw->y = fr->y;
    cw->parent = X11_ROOT_WINDOW;
    cw->frame_id = 0U;
    fr->used = 0;
    x11_send_configure_notify(cw);
}

void x11_wm_note_window_type(uint32_t win_id)
{
    struct x11_window *w = x11_window_at(win_id);
    if (w == NULL || w->is_frame || w->frame_id == 0U)
        return;
    if (window_is_dock(w))
        drop_server_frame(w);
}

static struct x11_window *create_frame_for(struct x11_window *cw)
{
    struct x11_window *fr = alloc_window_slot();
    if (fr == NULL)
        return NULL;
    fr->id = alloc_internal_id();
    fr->client = -1;
    fr->parent = X11_ROOT_WINDOW;
    fr->is_frame = 1;
    fr->client_win = cw->id;
    fr->x = cw->x;
    fr->y = cw->y;
    fr->w = (uint16_t)(cw->w + 2U * X11_FRAME_BORDER);
    fr->h = (uint16_t)(cw->h + X11_TITLE_H + X11_FRAME_BORDER);
    fr->mapped = 0;
    fr->workspace = x11_current_workspace;
    fr->z = (int)(++z_counter);
    cw->frame_id = fr->id;
    cw->parent = fr->id;
    cw->x = X11_FRAME_BORDER;
    cw->y = X11_TITLE_H;
    x11_mark_dirty();
    return fr;
}

static int create_window_pixels(struct x11_window *win)
{
    int mm = 0;
    win->pixels = x11_alloc_pixels(win->w, win->h, &mm);
    win->pixels_mmapped = mm;
    if (win->pixels != NULL)
        x11_fill_rect_px(x11_surface_make(win->pixels, win->w, win->h), 0, 0,
                         win->w, win->h, win->bg_pixel);
    return 0;
}

struct x11_window *x11_create_window(const struct x11_win_create *cr)
{
    struct x11_window *win;
    struct x11_window *par;

    if (cr == NULL)
        return NULL;
    if (cr->id == 0U || cr->id == X11_ROOT_WINDOW || x11_window_at(cr->id) != NULL)
        return NULL;
    if (cr->parent == X11_ROOT_WINDOW)
        par = x11_window_at(X11_ROOT_WINDOW);
    else
        par = x11_window_at(cr->parent);
    if (par == NULL || cr->w == 0U || cr->h == 0U)
        return NULL;
    win = alloc_window_slot();
    if (win == NULL)
        return NULL;
    win->id = cr->id;
    win->client = cr->client;
    win->parent = cr->parent;
    win->x = cr->x;
    win->y = cr->y;
    win->w = cr->w;
    win->h = cr->h;
    win->bw = cr->bw;
    win->depth = cr->depth ? cr->depth : 24U;
    win->class = (uint8_t)cr->wclass;
    win->bg_pixel = 0x00161b22U;
    win->has_bg = 1;
    win->colormap = X11_DEFAULT_COLORMAP;
    win->z = (int)(++z_counter);
    win->workspace = x11_current_workspace;
    if (parse_cw_values(win, cr->client, cr->mask, cr->values, 256U, NULL) < 0) {
        win->used = 0;
        return NULL;
    }
    create_window_pixels(win);
    if (cr->parent == X11_ROOT_WINDOW && !win->override_redirect &&
        !x11_external_wm && create_frame_for(win) == NULL) {
        x11_free_pixels(win->pixels, win->w, win->h, win->pixels_mmapped);
        win->used = 0;
        return NULL;
    }
    x11_mark_dirty();
    return win;
}

void x11_send_configure_notify(struct x11_window *w)
{
    uint8_t ev[32];
    int ax = 0;
    int ay = 0;
    if (w == NULL)
        return;
    x11_window_abs_xy(w, &ax, &ay);
    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_CONFIGURE_NOTIFY;
    xw_put32(ev + 4, w->id);
    xw_put32(ev + 8, w->id);
    xw_put32(ev + 12, 0U);
    xw_put16(ev + 16, (uint16_t)(int16_t)ax);
    xw_put16(ev + 18, (uint16_t)(int16_t)ay);
    xw_put16(ev + 20, w->w);
    xw_put16(ev + 22, w->h);
    xw_put16(ev + 24, w->bw);
    ev[26] = w->override_redirect ? 1U : 0U;
    x11_emit_event(w->id, ev, X11_MASK_STRUCTURE_NOTIFY);
}

void x11_send_map_notify(struct x11_window *w, int synthetic)
{
    uint8_t ev[32];
    (void)synthetic;
    if (w == NULL)
        return;
    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_MAP_NOTIFY;
    xw_put32(ev + 4, w->id);
    xw_put32(ev + 8, w->id);
    ev[12] = w->override_redirect ? 1U : 0U;
    x11_emit_event(w->id, ev, X11_MASK_STRUCTURE_NOTIFY);
}

static void send_expose(struct x11_window *w)
{
    uint8_t ev[32];
    if (w == NULL || !w->mapped)
        return;
    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_EXPOSE;
    xw_put32(ev + 4, w->id);
    xw_put16(ev + 8, 0U);
    xw_put16(ev + 10, 0U);
    xw_put16(ev + 12, w->w);
    xw_put16(ev + 14, w->h);
    xw_put16(ev + 16, 0U);
    x11_emit_event(w->id, ev, X11_MASK_EXPOSURE);
}

void x11_mark_window_exposed(struct x11_window *w)
{
    send_expose(w);
}

struct cfg_values {
    int have_x;
    int have_y;
    int have_w;
    int have_h;
    int16_t nx;
    int16_t ny;
    uint16_t nw;
    uint16_t nh;
    int raise;
};

static void parse_cfg_values(struct x11_window *w, uint32_t mask,
                             const uint8_t *values, struct cfg_values *cv)
{
    uint32_t off = 0;
    cv->nx = w->x;
    cv->ny = w->y;
    cv->nw = w->w;
    cv->nh = w->h;
    cv->raise = (mask & (X11_CFG_SIBLING | X11_CFG_STACK_MODE)) != 0U;
    if (mask & X11_CFG_X) { cv->nx = xw_i16(values + off); off += 4; cv->have_x = 1; }
    if (mask & X11_CFG_Y) { cv->ny = xw_i16(values + off); off += 4; cv->have_y = 1; }
    if (mask & X11_CFG_WIDTH) { cv->nw = (uint16_t)xw_u32(values + off); off += 4; cv->have_w = 1; }
    if (mask & X11_CFG_HEIGHT) { cv->nh = (uint16_t)xw_u32(values + off); off += 4; cv->have_h = 1; }
    if (mask & X11_CFG_BORDER_WIDTH) { w->bw = (uint16_t)xw_u32(values + off); off += 4; }
    if (mask & X11_CFG_SIBLING) { off += 4; }
    if (mask & X11_CFG_STACK_MODE) { off += 4; }
    (void)off;
}

static void configure_managed_window(struct x11_window *w, const struct cfg_values *cv)
{
    struct x11_window *frame = x11_window_at(w->frame_id);
    if (frame == NULL)
        return;
    if (cv->have_x) frame->x = cv->nx;
    if (cv->have_y) frame->y = cv->ny;
    if (cv->have_w && cv->nw > 0U) w->w = cv->nw;
    if (cv->have_h && cv->nh > 0U) w->h = cv->nh;
    if (cv->have_w || cv->have_h) {
        resize_pixels(w, w->w, w->h);
        frame->w = (uint16_t)(w->w + 2U * X11_FRAME_BORDER);
        frame->h = (uint16_t)(w->h + X11_TITLE_H + X11_FRAME_BORDER);
    }
    if (cv->raise)
        x11_raise_window(frame);
    x11_mark_dirty();
    x11_send_configure_notify(w);
    if (w->mapped && (cv->have_w || cv->have_h))
        send_expose(w);
}

int x11_configure_request_redirect(struct x11_window *w, int requester,
                                   uint32_t mask, const uint8_t *values)
{
    struct x11_window *par;
    struct cfg_values cv;
    uint8_t ev[32];
    uint32_t off = 0;
    int16_t x;
    int16_t y;
    uint16_t bw;
    uint16_t width;
    uint16_t height;
    uint16_t vmask = 0U;

    if (w == NULL || w->override_redirect || w->is_root)
        return 0;
    par = x11_window_at(w->parent);
    if (par == NULL)
        return 0;
    if (!x11_other_client_mask(par, X11_MASK_SUBSTRUCTURE_REDIRECT, requester))
        return 0;
    memset(&cv, 0, sizeof(cv));
    x = w->x;
    y = w->y;
    width = w->w;
    height = w->h;
    bw = w->bw;
    if (mask & X11_CFG_X) { x = xw_i16(values + off); off += 4; vmask |= X11_CFG_X; }
    if (mask & X11_CFG_Y) { y = xw_i16(values + off); off += 4; vmask |= X11_CFG_Y; }
    if (mask & X11_CFG_WIDTH) {
        uint32_t v = xw_u32(values + off);
        if (v > 0U && v < 65536U) width = (uint16_t)v;
        off += 4;
        vmask |= X11_CFG_WIDTH;
    }
    if (mask & X11_CFG_HEIGHT) {
        uint32_t v = xw_u32(values + off);
        if (v > 0U && v < 65536U) height = (uint16_t)v;
        off += 4;
        vmask |= X11_CFG_HEIGHT;
    }
    if (mask & X11_CFG_BORDER_WIDTH) {
        uint32_t v = xw_u32(values + off);
        if (v < 65536U) bw = (uint16_t)v;
        off += 4;
        vmask |= X11_CFG_BORDER_WIDTH;
    }
    if (mask & X11_CFG_SIBLING) { off += 4; vmask |= X11_CFG_SIBLING; }
    if (mask & X11_CFG_STACK_MODE) { off += 4; vmask |= X11_CFG_STACK_MODE; }
    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_CONFIGURE_REQUEST;
    xw_put32(ev + 4, par->id);
    xw_put32(ev + 8, w->id);
    xw_put16(ev + 12, (uint16_t)x);
    xw_put16(ev + 14, (uint16_t)y);
    xw_put16(ev + 16, width);
    xw_put16(ev + 18, height);
    xw_put16(ev + 20, bw);
    xw_put16(ev + 22, vmask);
    x11_emit_event_except(par->id, ev, X11_MASK_SUBSTRUCTURE_REDIRECT, requester);
    return 1;
}

void x11_reparent_window(struct x11_window *w, uint32_t new_parent,
                         int16_t x, int16_t y, int requester)
{
    struct x11_window *np;
    struct x11_window *oldp;
    uint8_t ev[32];
    int was_mapped;

    if (w == NULL || w->is_root || w->is_frame)
        return;
    if (new_parent == 0U || new_parent == w->id)
        return;
    np = x11_window_at(new_parent);
    if (np == NULL)
        return;
    for (struct x11_window *cur = np; cur != NULL && !cur->is_root; ) {
        if (cur->id == w->id)
            return;
        cur = x11_window_at(cur->parent);
    }
    oldp = x11_window_at(w->parent);
    was_mapped = w->mapped;

    if (was_mapped) {
        w->mapped = 0;
        memset(ev, 0, sizeof(ev));
        ev[0] = X11_EV_UNMAP_NOTIFY;
        xw_put32(ev + 4, w->id);
        xw_put32(ev + 8, w->id);
        ev[12] = 0;
        x11_emit_event(w->id, ev, X11_MASK_STRUCTURE_NOTIFY);
    }

    w->parent = new_parent;
    w->x = x;
    w->y = y;

    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_REPARENT_NOTIFY;
    xw_put32(ev + 4, w->id);
    xw_put32(ev + 8, w->id);
    xw_put32(ev + 12, new_parent);
    xw_put16(ev + 16, (uint16_t)x);
    xw_put16(ev + 18, (uint16_t)y);
    ev[20] = w->override_redirect ? 1U : 0U;
    x11_emit_event_except(w->id, ev, X11_MASK_STRUCTURE_NOTIFY, requester);
    if (oldp != NULL) {
        xw_put32(ev + 4, oldp->id);
        x11_emit_event_except(oldp->id, ev, X11_MASK_SUBSTRUCTURE_NOTIFY, requester);
    }
    if (np != NULL && (oldp == NULL || np->id != oldp->id)) {
        xw_put32(ev + 4, np->id);
        x11_emit_event_except(np->id, ev, X11_MASK_SUBSTRUCTURE_NOTIFY, requester);
    }

    if (was_mapped) {
        w->mapped = 1;
        x11_send_map_notify(w, 0);
        send_expose(w);
    }
    x11_mark_dirty();
}

int x11_configure_window(struct x11_window *w, uint32_t mask, const uint8_t *values)
{
    struct cfg_values cv;

    memset(&cv, 0, sizeof(cv));
    parse_cfg_values(w, mask, values, &cv);
    if (w->frame_id != 0U) {
        if (x11_window_at(w->frame_id) == NULL)
            return -1;
        configure_managed_window(w, &cv);
        return 0;
    }
    if (cv.have_x) w->x = cv.nx;
    if (cv.have_y) w->y = cv.ny;
    if ((cv.have_w || cv.have_h) && (cv.nw > 0U && cv.nh > 0U))
        resize_pixels(w, cv.nw, cv.nh);
    if (cv.raise)
        x11_raise_window(w);
    x11_mark_dirty();
    x11_send_configure_notify(w);
    if (w->mapped && (cv.have_w || cv.have_h))
        send_expose(w);
    return 0;
}

void x11_raise_window(struct x11_window *w)
{
    if (w == NULL)
        return;
    if (w->frame_id != 0U) {
        struct x11_window *fr = x11_window_at(w->frame_id);
        if (fr != NULL)
            fr->z = (int)(++z_counter);
    }
    w->z = (int)(++z_counter);
    x11_mark_dirty();
}

void x11_focus_set(uint32_t win_id, int notify)
{
    struct x11_window *oldw;
    struct x11_window *nw;
    uint32_t old = x11_focus_window;

    if (win_id == old) {
        nw = x11_window_at(win_id);
        if (notify && nw != NULL) {
            uint8_t ev[32];
            memset(ev, 0, sizeof(ev));
            ev[0] = X11_EV_FOCUS_IN;
            ev[1] = 0;
            xw_put32(ev + 4, nw->id);
            ev[8] = 0;
            x11_emit_event(nw->id, ev, X11_MASK_FOCUS_CHANGE);
        }
        return;
    }
    oldw = x11_window_at(old);
    if (notify && oldw != NULL && old != 0U) {
        uint8_t ev[32];
        memset(ev, 0, sizeof(ev));
        ev[0] = X11_EV_FOCUS_OUT;
        ev[1] = 0;
        xw_put32(ev + 4, oldw->id);
        ev[8] = 0;
        x11_emit_event(oldw->id, ev, X11_MASK_FOCUS_CHANGE);
    }
    x11_focus_window = win_id;
    x11_mark_dirty();
    nw = x11_window_at(win_id);
    if (notify && nw != NULL) {
        uint8_t ev[32];
        memset(ev, 0, sizeof(ev));
        ev[0] = X11_EV_FOCUS_IN;
        ev[1] = 0;
        xw_put32(ev + 4, nw->id);
        ev[8] = 0;
        x11_emit_event(nw->id, ev, X11_MASK_FOCUS_CHANGE);
    }
}

static void send_map_request(struct x11_window *w, int requester)
{
    struct x11_window *par = x11_window_at(w->parent);
    uint8_t ev[32];
    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_MAP_REQUEST;
    xw_put32(ev + 4, par != NULL ? par->id : X11_ROOT_WINDOW);
    xw_put32(ev + 8, w->id);
    x11_emit_event_except(par != NULL ? par->id : X11_ROOT_WINDOW, ev,
                          X11_MASK_SUBSTRUCTURE_REDIRECT, requester);
}

void x11_map_window(struct x11_window *w, int requester)
{
    struct x11_window *frame;
    struct x11_window *par;
    if (w == NULL || w->is_root)
        return;
    x11_wm_note_window_type(w->id);
    if (w->frame_id != 0U) {
        frame = x11_window_at(w->frame_id);
        if (frame == NULL)
            return;
        w->map_pending = 0;
        w->mapped = 1;
        frame->mapped = 1;
        frame->workspace = x11_current_workspace;
        frame->minimized = 0;
        frame->z = (int)(++z_counter);
        x11_send_map_notify(w, 0);
        send_expose(w);
        x11_focus_set(w->id, 1);
        x11_mark_dirty();
        return;
    }
    par = x11_window_at(w->parent);
    if (!w->override_redirect && par != NULL &&
        ((par->is_root && x11_external_wm) || !par->is_root) &&
        x11_other_client_mask(par, X11_MASK_SUBSTRUCTURE_REDIRECT, requester)) {
        w->map_pending = 1;
        send_map_request(w, requester);
        return;
    }
    w->map_pending = 0;
    w->mapped = 1;
    w->z = (int)(++z_counter);
    x11_send_map_notify(w, 0);
    send_expose(w);
    if (!w->override_redirect)
        x11_focus_set(w->id, 1);
    x11_mark_dirty();
}

static void focus_after_unmap(struct x11_window *gone)
{
    struct x11_window *best = NULL;
    int best_z = -1;
    if (gone == NULL || gone->id != x11_focus_window)
        return;
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *w = &x11_windows[i];
        int z = w->z;
        if (!w->used || !w->mapped || w->is_root || w->is_frame)
            continue;
        if (w->frame_id != 0U) {
            struct x11_window *fr = x11_window_at(w->frame_id);
            if (fr == NULL || !fr->mapped || fr->minimized ||
                fr->workspace != x11_current_workspace)
                continue;
            z = fr->z;
        } else if (w->parent != X11_ROOT_WINDOW) {
            continue;
        }
        if (best == NULL || z > best_z) {
            best = w;
            best_z = z;
        }
    }
    x11_focus_set(best != NULL ? best->id : 0U, 1);
}

void x11_unmap_window(struct x11_window *w)
{
    uint8_t ev[32];
    struct x11_window *frame;
    if (w == NULL || w->is_root)
        return;
    if (w->frame_id != 0U) {
        frame = x11_window_at(w->frame_id);
        if (frame != NULL)
            frame->mapped = 0;
    }
    w->mapped = 0;
    w->map_pending = 0;
    memset(ev, 0, sizeof(ev));
    ev[0] = X11_EV_UNMAP_NOTIFY;
    xw_put32(ev + 4, w->id);
    xw_put32(ev + 8, w->id);
    ev[12] = 0;
    x11_emit_event(w->id, ev, X11_MASK_STRUCTURE_NOTIFY);
    focus_after_unmap(w);
    x11_mark_dirty();
}

static void free_props(struct x11_window *w)
{
    for (int i = 0; i < X11_MAX_PROPS; i++) {
        if (w->props[i].used) {
            if (w->props[i].data != NULL)
                free(w->props[i].data);
            w->props[i].used = 0;
        }
    }
}

static void destroy_children(uint32_t parent_id)
{
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *c = &x11_windows[i];
        if (c->used && c->parent == parent_id) {
            if (c->pixels != NULL)
                x11_free_pixels(c->pixels, c->w, c->h, c->pixels_mmapped);
            c->pixels = NULL;
            free_props(c);
            c->used = 0;
        }
    }
}

void x11_destroy_window(uint32_t id, int notify)
{
    struct x11_window *w;
    uint32_t frame_id;

    if (id == X11_ROOT_WINDOW)
        return;
    w = x11_window_at(id);
    if (w == NULL)
        return;
    if (notify) {
        uint8_t ev[32];
        memset(ev, 0, sizeof(ev));
        ev[0] = X11_EV_DESTROY_NOTIFY;
        xw_put32(ev + 4, w->id);
        xw_put32(ev + 8, w->id);
        x11_emit_event(w->id, ev, X11_MASK_STRUCTURE_NOTIFY);
    }
    if (w->is_frame) {
        w->used = 0;
        x11_mark_dirty();
        return;
    }
    frame_id = w->frame_id;
    focus_after_unmap(w);
    destroy_children(w->id);
    if (w->pixels != NULL)
        x11_free_pixels(w->pixels, w->w, w->h, w->pixels_mmapped);
    w->pixels = NULL;
    free_props(w);
    w->used = 0;
    if (frame_id != 0U) {
        struct x11_window *fr = x11_window_at(frame_id);
        if (fr != NULL)
            fr->used = 0;
    }
    x11_mark_dirty();
}

static void destroy_client_pixmaps(int client)
{
    for (int i = 0; i < X11_MAX_PIXMAPS; i++) {
        if (x11_pixmaps[i].used && x11_pixmaps[i].client == client) {
            if (x11_pixmaps[i].pixels != NULL)
                x11_free_pixels(x11_pixmaps[i].pixels, x11_pixmaps[i].w,
                                x11_pixmaps[i].h, x11_pixmaps[i].pixels_mmapped);
            x11_pixmaps[i].used = 0;
        }
    }
}

static void destroy_client_gcs(int client)
{
    for (int i = 0; i < X11_MAX_GCS; i++) {
        if (x11_gcs[i].used && x11_gcs[i].client == client)
            x11_gcs[i].used = 0;
    }
}

void x11_destroy_client_resources(int client)
{
    x11_ungrab_client_keys(client);
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        if (x11_windows[i].used)
            x11_windows[i].client_masks[client] = 0;
    }
    for (int i = 0; i < X11_MAX_SELECTIONS; i++) {
        if (x11_selections[i].used && x11_selections[i].owner_client == client) {
            x11_selections[i].used = 0;
            x11_selections[i].owner = 0U;
        }
    }
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        if (x11_windows[i].used && !x11_windows[i].is_frame &&
            x11_windows[i].client == client) {
            x11_destroy_window(x11_windows[i].id, 0);
        }
    }
    destroy_client_pixmaps(client);
    destroy_client_gcs(client);
    if (hover_window != 0U && x11_window_at(hover_window) == NULL)
        hover_window = 0U;
    if (button_target != 0U && x11_window_at(button_target) == NULL)
        button_target = 0U;
    x11_update_external_wm();
    if (!x11_external_wm) {
        for (int i = 0; i < X11_MAX_WINDOWS; i++) {
            struct x11_window *w = &x11_windows[i];
            if (w->used && w->map_pending && !w->is_root && !w->is_frame &&
                w->client >= 0) {
                w->map_pending = 0;
                x11_map_window(w, w->client);
            }
        }
    }
}

void x11_switch_workspace(int ws)
{
    if (ws < 1 || ws > X11_WORKSPACES || ws == x11_current_workspace)
        return;
    x11_current_workspace = ws;
    drag_mode = 0;
    x11_mark_dirty();
    printf("REUNIX_X11_WORKSPACE %d\n", ws);
    fflush(stdout);
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *w = &x11_windows[i];
        if (w->used && w->is_frame && w->mapped && !w->minimized && w->workspace == ws) {
            struct x11_window *cw = x11_window_at(w->client_win);
            if (cw != NULL)
                send_expose(cw);
        }
    }
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *w = &x11_windows[i];
        if (w->used && w->is_frame && w->mapped && !w->minimized && w->workspace == ws) {
            x11_focus_set(w->client_win, 1);
            break;
        }
    }
}

static int in_rect(int px, int py, int x, int y, int w, int h)
{
    return px >= x && py >= y && px < x + w && py < y + h;
}

static int window_is_viewable(const struct x11_window *w)
{
    const struct x11_window *cur = w;
    int guard = 0;

    while (cur != NULL && !cur->is_root && guard++ < 16) {
        if (!cur->used || !cur->mapped)
            return 0;
        if (cur->is_frame &&
            (cur->workspace != x11_current_workspace || cur->minimized))
            return 0;
        if (cur->parent == X11_ROOT_WINDOW)
            break;
        cur = x11_window_at(cur->parent);
    }
    return cur != NULL;
}

static int window_contains_point(const struct x11_window *w, int px, int py,
                                 int *lx, int *ly)
{
    int ax;
    int ay;
    int x;
    int y;
    int ww;
    int hh;

    if (w == NULL || !window_is_viewable(w))
        return 0;
    x11_window_abs_xy(w, &ax, &ay);
    ww = (int)w->w + 2 * (int)w->bw;
    hh = (int)w->h + 2 * (int)w->bw;
    if (!in_rect(px, py, ax, ay, ww, hh))
        return 0;
    x = px - ax - (int)w->bw;
    y = py - ay - (int)w->bw;
    if (w->n_shape_input > 0) {
        if (!x11_shape_contains(w, w->shape_input, w->n_shape_input, x, y))
            return 0;
    } else if (w->n_shape_bounding > 0) {
        if (!x11_shape_contains(w, w->shape_bounding, w->n_shape_bounding,
                                x, y))
            return 0;
    }
    if (lx != NULL) *lx = x;
    if (ly != NULL) *ly = y;
    return 1;
}

static struct x11_window *deepest_pointer_window(struct x11_window *top,
                                                 int px, int py)
{
    struct x11_window *cur = top;
    int guard = 0;

    while (cur != NULL && guard++ < 16) {
        struct x11_window *next = NULL;
        int best_z = -1;
        for (int i = 0; i < X11_MAX_WINDOWS; i++) {
            struct x11_window *c = &x11_windows[i];
            if (!c->used || !c->mapped || c->is_root ||
                c->parent != cur->id || c->is_frame)
                continue;
            if (!window_contains_point(c, px, py, NULL, NULL))
                continue;
            if (c->z > best_z) {
                next = c;
                best_z = c->z;
            }
        }
        if (next == NULL)
            break;
        cur = next;
    }
    return cur;
}

static struct x11_window *find_toplevel_window(const struct x11_window *content)
{
    const struct x11_window *cur = content;
    int guard = 0;

    if (cur == NULL)
        return NULL;
    while (cur->parent != X11_ROOT_WINDOW && guard++ < 16) {
        struct x11_window *par = x11_window_at(cur->parent);
        if (par == NULL)
            break;
        cur = par;
        if (cur->is_frame)
            break;
    }
    return (struct x11_window *)cur;
}

static int find_top_window(int px, int py)
{
    int best = -1;
    int best_z = -1;
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *w = &x11_windows[i];
        if (!w->used || !w->mapped || w->is_root)
            continue;
        if (w->is_frame) {
            if (w->workspace != x11_current_workspace || w->minimized)
                continue;
        } else if (w->parent == X11_ROOT_WINDOW && w->frame_id == 0U) {
            /* external WM frame or override-redirect top-level */
        } else {
            continue;
        }
        if (!window_contains_point(w, px, py, NULL, NULL))
            continue;
        if (w->z > best_z) {
            best = i;
            best_z = w->z;
        }
    }
    return best;
}

static int hit_frame_button(int px, int py, const struct x11_window *w)
{
    int fx = w->x;
    int fy = w->y;
    int bx = fx + w->w - X11_FRAME_BORDER - X11_BTN_SIZE - 3;
    for (int region = 3; region <= 5; region++) {
        if (in_rect(px, py, bx, fy + 3, X11_BTN_SIZE, X11_BTN_SIZE))
            return region;
        bx -= (X11_BTN_SIZE + 3);
    }
    return 0;
}

static int hit_frame_content(int px, int py, const struct x11_window *w,
                             int *region, int *lx, int *ly,
                             struct x11_window **content_out)
{
    struct x11_window *cw;
    int tx;
    int ty;
    if (py < w->y + X11_TITLE_H) {
        *region = 2;
        *content_out = x11_window_at(w->client_win);
        return 1;
    }
    cw = x11_window_at(w->client_win);
    if (cw == NULL || !cw->mapped ||
        !in_rect(px, py, w->x + X11_FRAME_BORDER, w->y + X11_TITLE_H,
                 w->w - 2 * X11_FRAME_BORDER, w->h - X11_TITLE_H - X11_FRAME_BORDER)) {
        *region = 6;
        *content_out = cw;
        return 1;
    }
    tx = px - (w->x + X11_FRAME_BORDER);
    ty = py - (w->y + X11_TITLE_H);
    if (cw->n_shape_bounding > 0 &&
        !x11_shape_contains(cw, cw->shape_bounding, cw->n_shape_bounding, tx, ty)) {
        *region = 0;
        *content_out = NULL;
        return 0;
    }
    *region = 7;
    *lx = tx;
    *ly = ty;
    *content_out = cw;
    return 1;
}

static int hit_frame(int px, int py, const struct x11_window *w,
                     int *region, int *lx, int *ly,
                     struct x11_window **content_out)
{
    int button = hit_frame_button(px, py, w);
    if (button != 0) {
        *region = button;
        *content_out = x11_window_at(w->client_win);
        return 1;
    }
    return hit_frame_content(px, py, w, region, lx, ly, content_out);
}

static int hit_unmanaged(int px, int py, struct x11_window *w,
                         int *region, int *lx, int *ly,
                         struct x11_window **content_out)
{
    *lx = 0;
    *ly = 0;
    if (!window_contains_point(w, px, py, lx, ly)) {
        *region = 0;
        *content_out = NULL;
        return 0;
    }
    *region = 8;
    *content_out = w;
    return 1;
}

static int top_hit(int px, int py, int *region, int *lx, int *ly,
                   struct x11_window **content_out)
{
    int best = find_top_window(px, py);
    struct x11_window *w;
    if (best < 0)
        return 0;
    w = &x11_windows[best];
    if (w->is_frame)
        return hit_frame(px, py, w, region, lx, ly, content_out);
    return hit_unmanaged(px, py, deepest_pointer_window(w, px, py),
                         region, lx, ly, content_out);
}

static int mouse_to_xbutton(unsigned int bit)
{
    if (bit == 0U) return 1;
    if (bit == 1U) return 3;
    if (bit == 2U) return 2;
    return 0;
}

static void emit_pointer_event(uint32_t win_id, uint8_t type, uint8_t detail,
                               const struct x11_point *pt, uint16_t state)
{
    uint8_t ev[32];
    memset(ev, 0, sizeof(ev));
    ev[0] = type;
    ev[1] = detail;
    xw_put32(ev + 4, x11_time_now * 1000U);
    xw_put32(ev + 8, X11_ROOT_WINDOW);
    xw_put32(ev + 12, win_id);
    xw_put32(ev + 16, 0U);
    xw_put16(ev + 20, (uint16_t)(int16_t)pt->px);
    xw_put16(ev + 22, (uint16_t)(int16_t)pt->py);
    xw_put16(ev + 24, (uint16_t)(int16_t)pt->ex);
    xw_put16(ev + 26, (uint16_t)(int16_t)pt->ey);
    xw_put16(ev + 28, state);
    ev[30] = 1U;
    x11_emit_event(win_id, ev, 0U);
}

static void emit_crossing(uint8_t type, uint32_t win_id, int ex, int ey)
{
    uint8_t ev[32];
    uint32_t mask = (type == X11_EV_ENTER_NOTIFY) ? X11_MASK_ENTER_WINDOW : X11_MASK_LEAVE_WINDOW;
    memset(ev, 0, sizeof(ev));
    ev[0] = type;
    ev[1] = 0;
    xw_put32(ev + 4, x11_time_now * 1000U);
    xw_put32(ev + 8, X11_ROOT_WINDOW);
    xw_put32(ev + 12, win_id);
    xw_put32(ev + 16, 0U);
    xw_put16(ev + 20, (uint16_t)(int16_t)x11_pointer_x);
    xw_put16(ev + 22, (uint16_t)(int16_t)x11_pointer_y);
    xw_put16(ev + 24, (uint16_t)(int16_t)ex);
    xw_put16(ev + 26, (uint16_t)(int16_t)ey);
    xw_put16(ev + 28, x11_mod_state);
    ev[30] = 0U;
    ev[31] = 1U;
    x11_emit_event(win_id, ev, mask);
}

static uint16_t pointer_event_state(void)
{
    uint16_t s = x11_mod_state;
    if (x11_buttons & 1U) s |= 0x0100U;
    if (x11_buttons & 2U) s |= 0x0200U;
    if (x11_buttons & 4U) s |= 0x0400U;
    return s;
}

void x11_close_managed_window(struct x11_window *frame)
{
    uint32_t content_id;
    struct x11_window *cw;
    uint32_t protocols_atom;
    uint32_t delete_atom;
    struct x11_prop *p;

    if (frame == NULL)
        return;
    content_id = frame->is_frame ? frame->client_win : frame->id;
    cw = x11_window_at(content_id);
    if (cw == NULL)
        return;
    protocols_atom = x11_atom_intern("WM_PROTOCOLS", 1);
    delete_atom = x11_atom_intern("WM_DELETE_WINDOW", 1);
    p = x11_find_prop(cw->id, protocols_atom);
    if (p != NULL && p->format == 32U && p->nbytes >= 4U && delete_atom != 0U) {
        for (uint32_t k = 0; k + 4U <= p->nbytes; k += 4U) {
            if (xw_u32(p->data + k) == delete_atom) {
                uint8_t ev[32];
                memset(ev, 0, sizeof(ev));
                ev[0] = X11_EV_CLIENT_MESSAGE;
                ev[1] = 32U;
                xw_put32(ev + 4, cw->id);
                xw_put32(ev + 8, protocols_atom);
                xw_put32(ev + 12, delete_atom);
                xw_put32(ev + 16, x11_time_now * 1000U);
                x11_emit_event(cw->id, ev, 0U);
                return;
            }
        }
    }
    x11_destroy_window(cw->id, 1);
}

static void maximize_click(struct x11_window *frame)
{
    struct x11_window *cw;
    uint16_t panel_h;
    if (frame == NULL)
        return;
    cw = x11_window_at(frame->client_win);
    if (cw == NULL)
        return;
    if (!frame->maximized) {
        frame->save_x = frame->x;
        frame->save_y = frame->y;
        frame->save_w = frame->w;
        frame->save_h = frame->h;
        panel_h = X11_PANEL_H;
        frame->x = 0;
        frame->y = 0;
        frame->w = (uint16_t)x11_screen_width;
        frame->h = (uint16_t)(x11_screen_height - panel_h);
        frame->maximized = 1;
    } else {
        frame->x = frame->save_x;
        frame->y = frame->save_y;
        frame->w = frame->save_w;
        frame->h = frame->save_h;
        frame->maximized = 0;
    }
    resize_pixels(cw, (uint16_t)(frame->w - 2 * X11_FRAME_BORDER),
                  (uint16_t)(frame->h - X11_TITLE_H - X11_FRAME_BORDER));
    x11_send_configure_notify(cw);
    send_expose(cw);
}

static void apply_fullscreen(struct x11_window *cw, struct x11_window *frame, int on)
{
    if (on) {
        if (frame->fullscreen)
            return;
        frame->save_x = frame->x;
        frame->save_y = frame->y;
        frame->save_w = frame->w;
        frame->save_h = frame->h;
        frame->fullscreen = 1;
        frame->x = 0;
        frame->y = 0;
        frame->w = (uint16_t)x11_screen_width;
        frame->h = (uint16_t)x11_screen_height;
        cw->x = 0;
        cw->y = 0;
        resize_pixels(cw, (uint16_t)x11_screen_width, (uint16_t)x11_screen_height);
    } else {
        if (!frame->fullscreen)
            return;
        frame->fullscreen = 0;
        frame->x = frame->save_x;
        frame->y = frame->save_y;
        frame->w = frame->save_w;
        frame->h = frame->save_h;
        cw->x = X11_FRAME_BORDER;
        cw->y = X11_TITLE_H;
        resize_pixels(cw, (uint16_t)(frame->w - 2U * X11_FRAME_BORDER),
                      (uint16_t)(frame->h - X11_TITLE_H - X11_FRAME_BORDER));
    }
    x11_raise_window(frame);
    x11_send_configure_notify(cw);
    send_expose(cw);
}

void x11_wm_net_wm_state(uint32_t win_id, uint32_t action,
                         uint32_t a0, uint32_t a1)
{
    uint32_t fs = x11_atom_intern("_NET_WM_STATE_FULLSCREEN", 0);
    struct x11_window *cw = x11_window_at(win_id);
    struct x11_window *frame;
    int on;

    if (cw == NULL || cw->frame_id == 0U || fs == 0U)
        return;
    if (a0 != fs && a1 != fs)
        return;
    frame = x11_window_at(cw->frame_id);
    if (frame == NULL)
        return;
    on = (action == 2U) ? !frame->fullscreen : (action == 1U);
    if (on != frame->fullscreen) {
        apply_fullscreen(cw, frame, on);
        x11_mark_dirty();
    }
}

int x11_fullscreen_window_mapped(void)
{
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *w = &x11_windows[i];
        if (w->used && w->is_frame && w->mapped && w->fullscreen &&
            w->workspace == x11_current_workspace && !w->minimized)
            return 1;
    }
    return 0;
}

static struct x11_window *outermost_child(struct x11_window *top,
                                          struct x11_window *deep)
{
    struct x11_window *cur = deep;
    int guard = 0;

    while (cur != NULL && cur != top && guard++ < 16) {
        struct x11_window *par = x11_window_at(cur->parent);
        if (par == NULL || par == top)
            break;
        cur = par;
    }
    return cur != NULL ? cur : deep;
}

static void begin_frame_drag(struct x11_window *top, int region, int px, int py,
                             struct x11_window *content)
{
    x11_focus_set(content != NULL ? content->id : 0U, 1);
    x11_raise_window(top);
    if (region == 2) {
        drag_mode = 1;
        drag_off_x = px - top->x;
        drag_off_y = py - top->y;
    } else {
        drag_mode = 2;
        drag_last_x = px;
        drag_last_y = py;
    }
    drag_frame_id = top->id;
}

static void handle_frame_button(int region, struct x11_window *top,
                                struct x11_window *content, int px, int py)
{
    if (region == 3) {
        x11_close_managed_window(top);
    } else if (region == 4) {
        maximize_click(top);
    } else if (region == 5 && top != NULL) {
        top->minimized = 1;
        focus_after_unmap(content);
    } else if ((region == 2 || region == 6) && top != NULL) {
        begin_frame_drag(top, region, px, py, content);
    }
}

static struct x11_window *pointer_event_target(struct x11_window *deep,
                                               struct x11_window *top,
                                               int px, int py, uint32_t mask,
                                               int *tx, int *ty)
{
    struct x11_window *cur = deep;
    int guard = 0;

    if (deep == NULL)
        return NULL;
    if (mask == 0U) {
        x11_window_abs_xy(deep, tx, ty);
        *tx = px - *tx;
        *ty = py - *ty;
        return deep;
    }
    while (cur != NULL && !cur->is_root && guard++ < 16) {
        if (cur->client >= 0 && cur->client < X11_MAX_CLIENTS &&
            (cur->client_masks[cur->client] & mask) != 0U) {
            int ax = 0;
            int ay = 0;
            x11_window_abs_xy(cur, &ax, &ay);
            *tx = px - ax;
            *ty = py - ay;
            return cur;
        }
        if ((cur->do_not_propagate & mask) != 0U)
            break;
        if (cur == top)
            break;
        cur = x11_window_at(cur->parent);
    }
    {
        int ax = 0;
        int ay = 0;
        x11_window_abs_xy(deep, &ax, &ay);
        *tx = px - ax;
        *ty = py - ay;
    }
    return deep;
}

static void handle_content_press(struct x11_window *top, struct x11_window *content,
                                 int px, int py, int button)
{
    struct x11_point pt;
    struct x11_window *target;
    struct x11_window *client;
    int tx = 0;
    int ty = 0;

    client = outermost_child(top, content);
    x11_focus_set(client->id, 1);
    if (top != NULL && top->is_frame)
        x11_raise_window(top);
    button_target = content->id;
    drag_mode = 3;
    if (button == 0)
        return;
    target = pointer_event_target(content, top, px, py,
                                  X11_MASK_BUTTON_PRESS, &tx, &ty);
    if (target == NULL)
        target = content;
    button_target = target->id;
    printf("REUNIX_X11_BUTTON_DOWN x=%d y=%d button=%d win=0x%lx top=0x%lx\n",
           px, py, button, (unsigned long)target->id,
           (unsigned long)(top != NULL ? top->id : 0U));
    fflush(stdout);
    pt.px = px;
    pt.py = py;
    pt.ex = tx;
    pt.ey = ty;
    emit_pointer_event(target->id, X11_EV_BUTTON_PRESS, (uint8_t)button,
                       &pt, pointer_event_state());
}

static void handle_button_press(int px, int py, uint32_t bit)
{
    int region = 0;
    int lx = 0;
    int ly = 0;
    struct x11_window *content = NULL;
    struct x11_window *top;
    int button = mouse_to_xbutton(bit);

    if (x11_server_panel_shown() &&
        py >= (int)x11_screen_height - X11_PANEL_H) {
        x11_panel_click(px, py);
        return;
    }
    if (!top_hit(px, py, &region, &lx, &ly, &content))
        return;
    top = find_toplevel_window(content);
    if (region >= 2 && region <= 6) {
        handle_frame_button(region, top, content, px, py);
    } else if ((region == 7 || region == 8) && content != NULL) {
        handle_content_press(top, content, px, py, button);
    }
}

static void handle_button_release(int px, int py, uint32_t bit)
{
    int button = mouse_to_xbutton(bit);
    if (drag_mode == 3 && button_target != 0U) {
        struct x11_window *cw = x11_window_at(button_target);
        int ox = 0;
        int oy = 0;
        struct x11_point pt;
        printf("REUNIX_X11_BUTTON_UP x=%d y=%d button=%d win=0x%lx\n",
               px, py, button, (unsigned long)button_target);
        fflush(stdout);
        if (cw != NULL) {
            x11_client_area_origin(cw, &ox, &oy);
            pt.px = px;
            pt.py = py;
            pt.ex = px - ox;
            pt.ey = py - oy;
            emit_pointer_event(cw->id, X11_EV_BUTTON_RELEASE, (uint8_t)button,
                               &pt, pointer_event_state());
        }
    }
    drag_mode = 0;
    drag_frame_id = 0U;
    button_target = 0U;
}

static void drag_move_frame(int px, int py)
{
    struct x11_window *frame = x11_window_at(drag_frame_id);
    struct x11_window *cw;
    int nx;
    int ny;
    if (frame == NULL)
        return;
    cw = x11_window_at(frame->client_win);
    nx = px - drag_off_x;
    ny = py - drag_off_y;
    if (nx > (int)x11_screen_width - 40) nx = (int)x11_screen_width - 40;
    if (ny > (int)x11_screen_height - X11_PANEL_H - 24)
        ny = (int)x11_screen_height - X11_PANEL_H - 24;
    if (nx < -(int)frame->w + 40) nx = -(int)frame->w + 40;
    if (ny < 0) ny = 0;
    frame->x = (int16_t)nx;
    frame->y = (int16_t)ny;
    frame->maximized = 0;
    if (cw != NULL)
        x11_send_configure_notify(cw);
}

static void drag_resize_frame(int px, int py)
{
    struct x11_window *frame = x11_window_at(drag_frame_id);
    struct x11_window *cw;
    int nw;
    int nh;
    if (frame == NULL)
        return;
    cw = x11_window_at(frame->client_win);
    nw = (int)frame->w + (px - drag_last_x);
    nh = (int)frame->h + (py - drag_last_y);
    if (nw < 80) nw = 80;
    if (nh < 60) nh = 60;
    if (nw > (int)x11_screen_width) nw = (int)x11_screen_width;
    if (nh > (int)x11_screen_height - X11_PANEL_H)
        nh = (int)x11_screen_height - X11_PANEL_H;
    frame->w = (uint16_t)nw;
    frame->h = (uint16_t)nh;
    frame->maximized = 0;
    if (cw != NULL) {
        resize_pixels(cw, (uint16_t)(nw - 2 * X11_FRAME_BORDER),
                      (uint16_t)(nh - X11_TITLE_H - X11_FRAME_BORDER));
        x11_send_configure_notify(cw);
        send_expose(cw);
    }
    drag_last_x = px;
    drag_last_y = py;
}

static void drag_button_motion(int px, int py)
{
    struct x11_window *cw = x11_window_at(button_target);
    int ox = 0;
    int oy = 0;
    struct x11_point pt;
    if (cw == NULL)
        return;
    x11_client_area_origin(cw, &ox, &oy);
    if ((cw->event_mask & (X11_MASK_POINTER_MOTION | X11_MASK_BUTTON_MOTION)) == 0U)
        return;
    pt.px = px;
    pt.py = py;
    pt.ex = px - ox;
    pt.ey = py - oy;
    emit_pointer_event(cw->id, X11_EV_MOTION_NOTIFY, 0U, &pt, pointer_event_state());
}

static void update_hover(int px, int py)
{
    int region = 0;
    int lx = 0;
    int ly = 0;
    struct x11_window *content = NULL;
    uint32_t new_hover = 0U;
    struct x11_window *hw;
    int ox = 0;
    int oy = 0;
    struct x11_point pt;

    if (top_hit(px, py, &region, &lx, &ly, &content) &&
        (region == 7 || region == 8) && content != NULL) {
        new_hover = content->id;
    }
    if (new_hover != hover_window) {
        struct x11_window *oldw = x11_window_at(hover_window);
        if (oldw != NULL) {
            x11_client_area_origin(oldw, &ox, &oy);
            emit_crossing(X11_EV_LEAVE_NOTIFY, oldw->id, px - ox, py - oy);
        }
        hw = x11_window_at(new_hover);
        if (hw != NULL) {
            x11_client_area_origin(hw, &ox, &oy);
            emit_crossing(X11_EV_ENTER_NOTIFY, hw->id, px - ox, py - oy);
        }
        hover_window = new_hover;
    }
    hw = x11_window_at(hover_window);
    if (hw != NULL && (hw->client >= 0 && hw->client < X11_MAX_CLIENTS) &&
        (hw->client_masks[hw->client] & X11_MASK_POINTER_MOTION) != 0U) {
        x11_client_area_origin(hw, &ox, &oy);
        pt.px = px;
        pt.py = py;
        pt.ex = px - ox;
        pt.ey = py - oy;
        emit_pointer_event(hw->id, X11_EV_MOTION_NOTIFY, 0U, &pt, pointer_event_state());
    }
}

static void handle_mouse_motion(int px, int py)
{
    if (drag_mode == 1 && drag_frame_id != 0U)
        drag_move_frame(px, py);
    else if (drag_mode == 2 && drag_frame_id != 0U)
        drag_resize_frame(px, py);
    else if (drag_mode == 3 && button_target != 0U)
        drag_button_motion(px, py);
    else
        update_hover(px, py);
}

static struct x11_window *focused_content(void)
{
    struct x11_window *w = x11_window_at(x11_focus_window);
    if (w == NULL || !w->mapped)
        return NULL;
    if (w->is_frame && w->client_win != 0U) {
        w = x11_window_at(w->client_win);
        if (w == NULL || !w->mapped)
            return NULL;
    }
    return w;
}

static int collect_focus_order(int *order)
{
    int n = 0;
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *w = &x11_windows[i];
        if (!w->used || !w->mapped || w->is_root || w->is_frame)
            continue;
        if (w->frame_id != 0U) {
            struct x11_window *fr = x11_window_at(w->frame_id);
            if (fr == NULL || !fr->mapped || fr->minimized ||
                fr->workspace != x11_current_workspace)
                continue;
        } else if (w->parent != X11_ROOT_WINDOW) {
            continue;
        }
        order[n++] = i;
    }
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (x11_windows[order[i]].z > x11_windows[order[j]].z) {
                int tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
    }
    return n;
}

static void focus_next(void)
{
    int order[X11_MAX_WINDOWS];
    int n = collect_focus_order(order);
    int idx = -1;
    int next;
    if (n == 0)
        return;
    for (int i = 0; i < n; i++) {
        if (x11_windows[order[i]].id == x11_focus_window) {
            idx = i;
            break;
        }
    }
    next = order[(idx + 1) % n];
    x11_focus_set(x11_windows[next].id, 1);
    x11_raise_window(&x11_windows[next]);
}

static void handle_key_shortcut(int alt, int ctrl, uint8_t scan)
{
    if (alt && scan == 0x0fU) {
        focus_next();
        return;
    }
    if (alt && scan == 0x3eU) {
        struct x11_window *cw = focused_content();
        if (cw != NULL && cw->frame_id != 0U)
            x11_close_managed_window(x11_window_at(cw->frame_id));
        return;
    }
    if (ctrl && alt && (scan == 0x4bU || scan == 0x4dU)) {
        int ws = x11_current_workspace + (scan == 0x4dU ? 1 : -1);
        if (ws < 1) ws = X11_WORKSPACES;
        if (ws > X11_WORKSPACES) ws = 1;
        x11_switch_workspace(ws);
    }
}

#define X11_MAX_KEYGRABS 32

struct x11_keygrab {
    int used;
    int client;
    uint32_t window;
    uint8_t keycode;
    uint16_t modifiers;
};

static struct x11_keygrab x11_keygrabs[X11_MAX_KEYGRABS];
static int active_grab_client = -1;
static uint32_t active_grab_window = 0U;
static uint8_t active_grab_keycode = 0U;
static uint16_t active_grab_mods = 0U;

void x11_grab_key(int client, uint32_t window, uint8_t keycode, uint16_t modifiers)
{
    int i;
    int slot = -1;
    if (client < 0 || client >= X11_MAX_CLIENTS)
        return;
    for (i = 0; i < X11_MAX_KEYGRABS; i++) {
        if (x11_keygrabs[i].used && x11_keygrabs[i].client == client &&
            x11_keygrabs[i].window == window &&
            x11_keygrabs[i].keycode == keycode &&
            x11_keygrabs[i].modifiers == modifiers)
            return;
        if (!x11_keygrabs[i].used && slot < 0)
            slot = i;
    }
    if (slot < 0)
        return;
    x11_keygrabs[slot].used = 1;
    x11_keygrabs[slot].client = client;
    x11_keygrabs[slot].window = window;
    x11_keygrabs[slot].keycode = keycode;
    x11_keygrabs[slot].modifiers = modifiers;
}

void x11_ungrab_key(int client, uint32_t window, uint8_t keycode, uint16_t modifiers)
{
    int i;
    for (i = 0; i < X11_MAX_KEYGRABS; i++) {
        struct x11_keygrab *g = &x11_keygrabs[i];
        if (!g->used || g->client != client)
            continue;
        if (window != 0U && g->window != window)
            continue;
        if (keycode != 0U && g->keycode != keycode)
            continue;
        if (modifiers != 0x8000U && g->modifiers != modifiers)
            continue;
        g->used = 0;
    }
}

void x11_ungrab_client_keys(int client)
{
    int i;
    for (i = 0; i < X11_MAX_KEYGRABS; i++) {
        if (x11_keygrabs[i].used && x11_keygrabs[i].client == client)
            x11_keygrabs[i].used = 0;
    }
    if (active_grab_client == client)
        active_grab_client = -1;
}

static void fill_key_event(uint8_t ev[32], const struct reunix_kbd_event *kev,
                           uint16_t state, uint32_t event_win, uint32_t child_win)
{
    memset(ev, 0, 32U);
    ev[0] = kev->pressed ? X11_EV_KEY_PRESS : X11_EV_KEY_RELEASE;
    ev[1] = (uint8_t)(kev->scancode + 8U);
    xw_put32(ev + 4, x11_time_now * 1000U);
    xw_put32(ev + 8, X11_ROOT_WINDOW);
    xw_put32(ev + 12, event_win);
    xw_put32(ev + 16, child_win);
    xw_put16(ev + 20, (uint16_t)(int16_t)x11_pointer_x);
    xw_put16(ev + 22, (uint16_t)(int16_t)x11_pointer_y);
    xw_put16(ev + 24, (uint16_t)(int16_t)x11_pointer_x);
    xw_put16(ev + 26, (uint16_t)(int16_t)x11_pointer_y);
    xw_put16(ev + 28, state);
    ev[30] = 1U;
}

static void emit_key_event(const struct reunix_kbd_event *kev, uint16_t state)
{
    struct x11_window *cw = focused_content();
    uint8_t ev[32];
    int ox = 0;
    int oy = 0;
    if (cw == NULL)
        return;
    x11_client_area_origin(cw, &ox, &oy);
    fill_key_event(ev, kev, state, cw->id, 0U);
    xw_put16(ev + 24, (uint16_t)(int16_t)(x11_pointer_x - ox));
    xw_put16(ev + 26, (uint16_t)(int16_t)(x11_pointer_y - oy));
    x11_emit_event(cw->id, ev,
                   kev->pressed ? X11_MASK_KEY_PRESS : X11_MASK_KEY_RELEASE);
}

static void emit_grab_key_event(int client, uint32_t grab_win,
                                const struct reunix_kbd_event *kev, uint16_t state)
{
    uint8_t ev[32];
    if (client < 0 || client >= X11_MAX_CLIENTS || !x11_clients[client].used)
        return;
    fill_key_event(ev, kev, state, grab_win, 0U);
    x11_send_event_to_client(client, ev);
}

static int keygrab_deliver(const struct reunix_kbd_event *kev, uint16_t state,
                           uint8_t keycode)
{
    int i;
    if (active_grab_client >= 0) {
        if (!x11_clients[active_grab_client].used) {
            active_grab_client = -1;
        } else {
            emit_grab_key_event(active_grab_client, active_grab_window, kev, state);
            if (!kev->pressed &&
                ((state & active_grab_mods) == 0U ||
                 (active_grab_mods == 0U && keycode == active_grab_keycode)))
                active_grab_client = -1;
            return 1;
        }
    }
    if (!kev->pressed)
        return 0;
    for (i = 0; i < X11_MAX_KEYGRABS; i++) {
        struct x11_keygrab *g = &x11_keygrabs[i];
        if (!g->used || !x11_clients[g->client].used)
            continue;
        if (g->keycode != 0U && g->keycode != keycode)
            continue;
        if ((state & (X11_STATE_SHIFT | X11_STATE_CONTROL | X11_STATE_MOD1)) !=
            (g->modifiers & (X11_STATE_SHIFT | X11_STATE_CONTROL | X11_STATE_MOD1)))
            continue;
        active_grab_client = g->client;
        active_grab_window = g->window;
        active_grab_keycode = keycode;
        active_grab_mods = (uint16_t)(g->modifiers &
            (X11_STATE_SHIFT | X11_STATE_CONTROL | X11_STATE_MOD1));
        emit_grab_key_event(g->client, g->window, kev, state);
        return 1;
    }
    return 0;
}

static void handle_key(const struct reunix_kbd_event *kev)
{
    int alt = (kev->modifiers & REUNIX_KBD_MOD_ALT) != 0;
    int ctrl = (kev->modifiers & REUNIX_KBD_MOD_CTRL) != 0;
    int shift = (kev->modifiers & REUNIX_KBD_MOD_SHIFT) != 0;
    uint16_t state = 0U;
    uint8_t scan = (uint8_t)(kev->scancode & 0x7fU);

    if (shift) state |= X11_STATE_SHIFT;
    if (ctrl) state |= X11_STATE_CONTROL;
    if (alt) state |= X11_STATE_MOD1;
    x11_mod_state = state;
    if (keygrab_deliver(kev, state, (uint8_t)(scan + 8U)))
        return;
    if (kev->pressed && !x11_external_wm) {
        handle_key_shortcut(alt, ctrl, scan);
        if ((alt && (scan == 0x0fU || scan == 0x3eU)) ||
            (ctrl && alt && (scan == 0x4bU || scan == 0x4dU)))
            return;
    }
    emit_key_event(kev, state);
}

static void handle_mouse_event(const struct reunix_mouse_event *mev)
{
    int px = (int)x11_pointer_x + (int)mev->delta_x;
    int py = (int)x11_pointer_y + (int)mev->delta_y;
    uint32_t cur = (uint32_t)(mev->buttons & 7U);
    if (px < 0) px = 0;
    if (py < 0) py = 0;
    if (px >= (int)x11_screen_width) px = (int)x11_screen_width - 1;
    if (py >= (int)x11_screen_height) py = (int)x11_screen_height - 1;
    x11_pointer_x = px;
    x11_pointer_y = py;
    x11_mark_dirty();
    handle_mouse_motion(px, py);
    for (int bit = 0; bit < 3; bit++) {
        uint32_t mask = 1U << (unsigned)bit;
        if ((cur & mask) && !(mouse_prev_buttons & mask)) {
            handle_button_press(px, py, (uint32_t)bit);
            x11_buttons |= mask;
        } else if (!(cur & mask) && (mouse_prev_buttons & mask)) {
            handle_button_release(px, py, (uint32_t)bit);
            x11_buttons &= ~mask;
        }
    }
    mouse_prev_buttons = cur;
}

static void poll_mouse(void)
{
    struct reunix_mouse_event mev;
    if (x11_mouse_fd < 0)
        return;
    while (v7_read(x11_mouse_fd, &mev, sizeof(mev)) == (int)sizeof(mev))
        handle_mouse_event(&mev);
}

static void poll_keyboard(void)
{
    struct reunix_kbd_event kev;
    if (x11_kbd_fd < 0)
        return;
    while (v7_read(x11_kbd_fd, &kev, sizeof(kev)) == (int)sizeof(kev))
        handle_key(&kev);
}

void x11_inject_key(const struct reunix_kbd_event *kev)
{
    x11_mark_dirty();
    handle_key(kev);
}

void x11_inject_mouse(const struct reunix_mouse_event *mev)
{
    handle_mouse_event(mev);
}

void x11_input_poll(void)
{
    x11_time_now = x11_now_sec();
#ifdef REUNIX_SVR4
    {
        extern void reunix_s4_ps2_poll(void);
        reunix_s4_ps2_poll();
    }
#else
    poll_mouse();
    poll_keyboard();
#endif
}
