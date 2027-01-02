/* ReUnix project code; not part of original Research Unix V7.
 * Framebuffer DDX and software compositor for the ReUnix X11 display server:
 * back buffer over /dev/fb0, per-window pixel stores, decorations, panel. */

#include "x11_internal.h"
#include "x11_font.h"

#ifdef REUNIX_SVR4
int reunix_s4_vbe_init(uint32_t *out_w, uint32_t *out_h);
void reunix_s4_vbe_present(const uint32_t *pixels, uint32_t w, uint32_t h);
#endif

struct x11_client x11_clients[X11_MAX_CLIENTS];
struct x11_window x11_windows[X11_MAX_WINDOWS];
struct x11_pixmap x11_pixmaps[X11_MAX_PIXMAPS];
struct x11_gc x11_gcs[X11_MAX_GCS];
struct x11_selection x11_selections[X11_MAX_SELECTIONS];

uint32_t x11_screen_width = 2560U;
uint32_t x11_screen_height = 1600U;
int32_t x11_pointer_x = 1280;
int32_t x11_pointer_y = 800;
uint32_t x11_buttons = 0U;
uint16_t x11_mod_state = 0U;
uint32_t x11_focus_window = 0U;
int x11_current_workspace = 1;
uint32_t x11_time_now = 0U;
int x11_dirty = 1;
int x11_fb_fd = -1;
int x11_mouse_fd = -1;
int x11_kbd_fd = -1;

static struct reunix_fb_info fb_info;
static uint32_t *backbuf = NULL;
static uint32_t backbuf_bytes = 0U;
static int backbuf_mmapped = 0;
static uint32_t *root_image = NULL;
static uint32_t root_image_bytes = 0U;
static int root_image_valid = 0;

struct panel_hit {
    int kind;
    int value;
    int16_t x;
    int16_t y;
    uint16_t w;
    uint16_t h;
};
static struct panel_hit panel_hits[12];
static int panel_hit_count = 0;
static int server_panel_shown = 0;

static int in_rect_list(const struct x11_rect *rects, int n, int x, int y)
{
    for (int i = 0; i < n; i++) {
        if (x >= rects[i].x && y >= rects[i].y &&
            x < (int)rects[i].x + (int)rects[i].w &&
            y < (int)rects[i].y + (int)rects[i].h)
            return 1;
    }
    return 0;
}

int x11_shape_contains(const struct x11_window *w, const struct x11_rect *rects,
                       int nrects, int x, int y)
{
    (void)w;
    if (nrects <= 0)
        return 1;
    return in_rect_list(rects, nrects, x, y);
}

uint32_t *x11_alloc_pixels(uint32_t w, uint32_t h, int *mmapped)
{
    uint32_t bytes;
    struct v7_mmap_req mreq;
    uint32_t *p;

    if (mmapped != NULL)
        *mmapped = 0;
    if (w == 0U || h == 0U || w > 4096U || h > 4096U)
        return NULL;
    bytes = w * h * 4U;
    if (bytes / 4U != w * h)
        return NULL;
    memset(&mreq, 0, sizeof(mreq));
    mreq.len = bytes;
    mreq.prot = V7_PROT_READ | V7_PROT_WRITE;
    mreq.flags = V7_MAP_PRIVATE | V7_MAP_ANON;
    mreq.fd = -1;
    p = (uint32_t *)v7_mmap_raw(&mreq);
    if (p != NULL && p != (uint32_t *)(uint32_t)-1) {
        if (mmapped != NULL)
            *mmapped = 1;
        memset(p, 0, bytes);
        return p;
    }
    p = (uint32_t *)malloc(bytes);
    if (p == NULL)
        return NULL;
    memset(p, 0, bytes);
    return p;
}

void x11_free_pixels(uint32_t *pixels, uint32_t w, uint32_t h, int mmapped)
{
    if (pixels == NULL)
        return;
    if (mmapped)
        v7_munmap((uint32_t)(uintptr_t)pixels, w * h * 4U);
    else
        free(pixels);
}

struct x11_window *x11_window_at(uint32_t id)
{
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        if (x11_windows[i].used && x11_windows[i].id == id)
            return &x11_windows[i];
    }
    return NULL;
}

struct x11_pixmap *x11_pixmap_at(uint32_t id)
{
    for (int i = 0; i < X11_MAX_PIXMAPS; i++) {
        if (x11_pixmaps[i].used && x11_pixmaps[i].id == id)
            return &x11_pixmaps[i];
    }
    return NULL;
}

struct x11_gc *x11_gc_at(uint32_t id)
{
    for (int i = 0; i < X11_MAX_GCS; i++) {
        if (x11_gcs[i].used && x11_gcs[i].id == id)
            return &x11_gcs[i];
    }
    return NULL;
}

uint32_t *x11_drawable_pixels(uint32_t id, uint32_t *w, uint32_t *h, uint8_t *depth)
{
    struct x11_window *win = x11_window_at(id);
    struct x11_pixmap *pm;
    if (id == X11_ROOT_WINDOW && root_image != NULL) {
        if (w != NULL) *w = x11_screen_width;
        if (h != NULL) *h = x11_screen_height;
        if (depth != NULL) *depth = 24U;
        root_image_valid = 1;
        return root_image;
    }
    if (id == X11_ROOT_WINDOW && backbuf != NULL) {
        if (w != NULL) *w = x11_screen_width;
        if (h != NULL) *h = x11_screen_height;
        if (depth != NULL) *depth = 24U;
        return backbuf;
    }
    if (win != NULL) {
        if (w != NULL) *w = win->w;
        if (h != NULL) *h = win->h;
        if (depth != NULL) *depth = win->depth;
        return win->pixels;
    }
    pm = x11_pixmap_at(id);
    if (pm != NULL) {
        if (w != NULL) *w = pm->w;
        if (h != NULL) *h = pm->h;
        if (depth != NULL) *depth = pm->depth;
        return pm->pixels;
    }
    return NULL;
}

void x11_fill_rect_px(struct x11_surface s, int x, int y,
                      int width, int height, uint32_t color)
{
    int x0 = x;
    int y0 = y;
    int x1 = x + width;
    int y1 = y + height;
    if (s.pixels == NULL)
        return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int)s.w) x1 = (int)s.w;
    if (y1 > (int)s.h) y1 = (int)s.h;
    color |= 0xff000000U;
    for (int r = y0; r < y1; r++) {
        uint32_t *line = s.pixels + (uint32_t)r * s.w;
        for (int c = x0; c < x1; c++)
            line[c] = color;
    }
}

static void draw_char_px(struct x11_surface s, int x, int y, char ch, uint32_t color)
{
    for (int row = 0; row < 7; row++) {
        uint8_t bits = x11_font_row(ch, row);
        for (int col = 0; col < 5; col++) {
            int px = x + col;
            int py = y + row - 6;
            if ((bits & (1U << (4 - col))) != 0U &&
                px >= 0 && py >= 0 && px < (int)s.w && py < (int)s.h)
                s.pixels[(uint32_t)py * s.w + (uint32_t)px] = color | 0xff000000U;
        }
    }
}

void x11_text_px(struct x11_surface s, int x, int y,
                 const char *text, uint32_t len, uint32_t color)
{
    for (uint32_t i = 0; i < len; i++)
        draw_char_px(s, x + (int)(i * 6U), y, text[i], color);
}

void x11_line_px(struct x11_surface s, int x0, int y0,
                 int x1, int y1, uint32_t color)
{
    int dx = (x1 >= x0) ? (x1 - x0) : (x0 - x1);
    int dy = (y1 >= y0) ? (y1 - y0) : (y0 - y1);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx - dy;
    int more = 1;
    int guard = 0;

    while (more && guard < 8192) {
        guard++;
        if (s.pixels != NULL && x0 >= 0 && y0 >= 0 &&
            x0 < (int)s.w && y0 < (int)s.h)
            s.pixels[(uint32_t)y0 * s.w + (uint32_t)x0] = color | 0xff000000U;
        more = !(x0 == x1 && y0 == y1);
        if (more) {
            int e2 = 2 * err;
            if (e2 > -dy) { err -= dy; x0 += sx; }
            if (e2 < dx) { err += dx; y0 += sy; }
        }
    }
}

static void blit_content(struct x11_surface dst, int dx, int dy,
                         const struct x11_surface *src,
                         const struct x11_rect *clip_rects, int nclip)
{
    if (src == NULL || src->pixels == NULL)
        return;
    for (int y = 0; y < (int)src->h; y++) {
        int ty = dy + y;
        if (ty < 0 || ty >= (int)dst.h)
            continue;
        for (int x = 0; x < (int)src->w; x++) {
            int tx = dx + x;
            if (tx < 0 || tx >= (int)dst.w)
                continue;
            if (nclip > 0 && !in_rect_list(clip_rects, nclip, tx, ty))
                continue;
            dst.pixels[(uint32_t)ty * dst.w + (uint32_t)tx] =
                src->pixels[(uint32_t)y * src->w + (uint32_t)x] | 0xff000000U;
        }
    }
}

static void draw_cursor(struct x11_surface s)
{
    static const char *arrow[14] = {
        "X...........",
        "XX..........",
        "XWX.........",
        "XWWX........",
        "XWWWX.......",
        "XWWWWX......",
        "XWWWWWX.....",
        "XWWWWWWX....",
        "XWWWWWWWX...",
        "XWWWWWXXXX..",
        "XWWXWWX.....",
        "XWX.XWWX....",
        "XX...XWWX...",
        "X.....XX...."
    };
    for (int r = 0; r < 14; r++) {
        for (int c = 0; c < 12; c++) {
            char ch = arrow[r][c];
            int px = x11_pointer_x + c;
            int py = x11_pointer_y + r;
            if (ch == '.' || px < 0 || py < 0 || px >= (int)s.w || py >= (int)s.h)
                continue;
            s.pixels[(uint32_t)py * s.w + (uint32_t)px] =
                (ch == 'X') ? 0xff101010U : 0xffffffffU;
        }
    }
}

int x11_current_ws_visible(const struct x11_window *frame)
{
    if (frame == NULL)
        return 0;
    return frame->workspace == x11_current_workspace;
}

static int top_level_kind(const struct x11_window *w)
{
    if (w->is_frame)
        return 1;
    if (w->parent == X11_ROOT_WINDOW && w->frame_id == 0U && !w->is_root)
        return 1;
    return 0;
}

static void draw_frame_decoration(struct x11_surface dst, const struct x11_window *frame)
{
    const struct x11_window *content = x11_window_at(frame->client_win);
    uint32_t accent = 0xff3daee9U;
    uint32_t title_bg = 0xff2b3440U;
    uint32_t text_color = 0xffe6edf3U;
    int focused = (content != NULL && content->id == x11_focus_window);
    int fx = frame->x;
    int fy = frame->y;
    int fw = frame->w;
    int fh = frame->h;
    char title[64];
    uint32_t tlen;
    int bx;

    if (frame->fullscreen)
        return;
    if (!focused) {
        accent = 0xff4b5563U;
        title_bg = 0xff222a33U;
        text_color = 0xffb6c2cfU;
    }
    x11_fill_rect_px(dst, fx, fy, fw, fh, accent);
    x11_fill_rect_px(dst, fx + X11_FRAME_BORDER, fy + X11_FRAME_BORDER,
                     fw - 2 * X11_FRAME_BORDER, X11_TITLE_H - X11_FRAME_BORDER, title_bg);
    tlen = x11_window_title(content, title, sizeof(title));
    x11_fill_rect_px(dst, fx + X11_FRAME_BORDER, fy + 4, 3, 3, 0xff3daee9U);
    x11_text_px(dst, fx + 12, fy + 15, title, tlen, text_color);
    bx = fx + fw - X11_FRAME_BORDER - X11_BTN_SIZE - 3;
    x11_fill_rect_px(dst, bx, fy + 3, X11_BTN_SIZE, X11_BTN_SIZE, 0xffd64545U);
    x11_line_px(dst, bx + 4, fy + 7, bx + 11, fy + 14, 0xffffffffU);
    x11_line_px(dst, bx + 11, fy + 7, bx + 4, fy + 14, 0xffffffffU);
    bx -= (X11_BTN_SIZE + 3);
    x11_fill_rect_px(dst, bx, fy + 3, X11_BTN_SIZE, X11_BTN_SIZE, 0xff3d6ea9U);
    x11_line_px(dst, bx + 4, fy + 7, bx + 11, fy + 7, 0xffffffffU);
    x11_line_px(dst, bx + 4, fy + 14, bx + 11, fy + 14, 0xffffffffU);
    x11_line_px(dst, bx + 4, fy + 7, bx + 4, fy + 14, 0xffffffffU);
    x11_line_px(dst, bx + 11, fy + 7, bx + 11, fy + 14, 0xffffffffU);
    bx -= (X11_BTN_SIZE + 3);
    x11_fill_rect_px(dst, bx, fy + 3, X11_BTN_SIZE, X11_BTN_SIZE, 0xffc9a227U);
    x11_line_px(dst, bx + 4, fy + 14, bx + 11, fy + 14, 0xffffffffU);
}

static int make_clip(const struct x11_window *content, int ox, int oy,
                     struct x11_rect *clip)
{
    int nclip = 0;
    if (content->n_shape_bounding > 0) {
        for (int j = 0; j < content->n_shape_bounding && nclip < X11_MAX_SHAPE_RECTS; j++) {
            clip[nclip].x = (int16_t)(ox + content->shape_bounding[j].x);
            clip[nclip].y = (int16_t)(oy + content->shape_bounding[j].y);
            clip[nclip].w = content->shape_bounding[j].w;
            clip[nclip].h = content->shape_bounding[j].h;
            nclip++;
        }
    } else {
        clip[0].x = (int16_t)ox;
        clip[0].y = (int16_t)oy;
        clip[0].w = content->w;
        clip[0].h = content->h;
        nclip = 1;
    }
    return nclip;
}

static void render_frame_window(struct x11_surface dst, const struct x11_window *w)
{
    const struct x11_window *content = x11_window_at(w->client_win);
    struct x11_rect clip[X11_MAX_SHAPE_RECTS];
    int nclip;
    int ox;
    int oy;
    struct x11_surface csrc;

    if (!x11_current_ws_visible(w) || w->minimized)
        return;
    draw_frame_decoration(dst, w);
    if (content == NULL || !content->mapped || content->pixels == NULL)
        return;
    ox = w->x + content->x;
    oy = w->y + content->y;
    nclip = make_clip(content, ox, oy, clip);
    csrc = x11_surface_make(content->pixels, content->w, content->h);
    blit_content(dst, ox, oy, &csrc, clip, nclip);
}

static void render_window_pixels(struct x11_surface dst, const struct x11_window *w,
                                 int ax, int ay,
                                 int cx0, int cy0, int cx1, int cy1)
{
    if (w->pixels == NULL)
        return;
    for (int y = 0; y < (int)w->h; y++) {
        int ty = ay + y;
        if (ty < cy0 || ty >= cy1 || ty < 0 || ty >= (int)dst.h)
            continue;
        for (int x = 0; x < (int)w->w; x++) {
            int tx = ax + x;
            if (tx < cx0 || tx >= cx1 || tx < 0 || tx >= (int)dst.w)
                continue;
            if (w->n_shape_bounding > 0 &&
                !in_rect_list(w->shape_bounding, w->n_shape_bounding, x, y))
                continue;
            dst.pixels[(uint32_t)ty * dst.w + (uint32_t)tx] =
                w->pixels[(uint32_t)y * w->w + (uint32_t)x] | 0xff000000U;
        }
    }
}

static void render_tree_child(struct x11_surface dst, struct x11_window *w,
                              int ax, int ay,
                              int clipx0, int clipy0, int clipx1, int clipy1)
{
    int cx0;
    int cy0;
    int cx1;
    int cy1;
    int kids[X11_MAX_WINDOWS];
    int nkids = 0;

    if (!w->used || !w->mapped)
        return;
    if (w->is_frame) {
        render_frame_window(dst, w);
        return;
    }
    cx0 = ax;
    cy0 = ay;
    cx1 = ax + (int)w->w;
    cy1 = ay + (int)w->h;
    if (cx0 < clipx0) cx0 = clipx0;
    if (cy0 < clipy0) cy0 = clipy0;
    if (cx1 > clipx1) cx1 = clipx1;
    if (cy1 > clipy1) cy1 = clipy1;
    if (cx0 >= cx1 || cy0 >= cy1)
        return;
    render_window_pixels(dst, w, ax, ay, cx0, cy0, cx1, cy1);
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        struct x11_window *c = &x11_windows[i];
        if (c->used && c->mapped && c->parent == w->id && !c->is_root)
            kids[nkids++] = i;
    }
    for (int i = 0; i < nkids - 1; i++) {
        for (int j = i + 1; j < nkids; j++) {
            if (x11_windows[kids[j]].z < x11_windows[kids[i]].z) {
                int tmp = kids[i];
                kids[i] = kids[j];
                kids[j] = tmp;
            }
        }
    }
    for (int i = 0; i < nkids; i++) {
        struct x11_window *c = &x11_windows[kids[i]];
        render_tree_child(dst, c, ax + (int)c->x, ay + (int)c->y,
                          cx0, cy0, cx1, cy1);
    }
}

static void render_unmanaged_window(struct x11_surface dst, struct x11_window *w)
{
    render_tree_child(dst, w, (int)w->x, (int)w->y, 0, 0,
                      (int)dst.w, (int)dst.h);
}

static void sort_window_order(int *order, int count)
{
    for (int i = 0; i < count - 1; i++) {
        for (int j = i + 1; j < count; j++) {
            if (x11_windows[order[j]].z < x11_windows[order[i]].z) {
                int tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
    }
}

static int collect_window_order(int *order)
{
    int count = 0;
    for (int i = 0; i < X11_MAX_WINDOWS; i++) {
        if (x11_windows[i].used && x11_windows[i].mapped &&
            top_level_kind(&x11_windows[i]))
            order[count++] = i;
    }
    sort_window_order(order, count);
    return count;
}

static void render_background(struct x11_surface dst)
{
    if (root_image_valid && root_image != NULL && root_image_bytes >= dst.w * dst.h * 4U) {
        memcpy(dst.pixels, root_image, (size_t)dst.w * dst.h * 4U);
        return;
    }
    for (uint32_t band = 0; band < dst.h; band++) {
        uint32_t t = (band * 20U) / (dst.h ? dst.h : 1U);
        uint32_t color = 0xff000000U | ((0x12U + t) << 16) |
                         ((0x1aU + t) << 8) | (0x24U + t);
        x11_fill_rect_px(dst, 0, (int)band, (int)dst.w, 1, color);
    }
    x11_fill_rect_px(dst, 0, 0, (int)dst.w, 2, 0xff3daee9U);
}

static void add_panel_hit(int kind, int value, int x, int y, int w, int h)
{
    if (panel_hit_count >= 12)
        return;
    panel_hits[panel_hit_count].kind = kind;
    panel_hits[panel_hit_count].value = value;
    panel_hits[panel_hit_count].x = (int16_t)x;
    panel_hits[panel_hit_count].y = (int16_t)y;
    panel_hits[panel_hit_count].w = (uint16_t)w;
    panel_hits[panel_hit_count].h = (uint16_t)h;
    panel_hit_count++;
}

static void render_panel_workspaces(struct x11_surface dst, int py)
{
    int x = 6;
    for (int i = 0; i < X11_WORKSPACES; i++) {
        uint32_t bg = (i + 1 == x11_current_workspace) ? 0xff3daee9U : 0xff28313cU;
        char label[2];
        x11_fill_rect_px(dst, x, py + 4, 26, 20, bg);
        label[0] = (char)('1' + i);
        label[1] = '\0';
        x11_text_px(dst, x + 10, py + 18, label, 1, 0xffffffffU);
        add_panel_hit(1, i + 1, x, py + 4, 26, 20);
        x += 30;
    }
}

static void render_panel_tasks(struct x11_surface dst, int py, int x0)
{
    int x = x0;
    for (int i = 0; i < X11_MAX_WINDOWS && panel_hit_count < 12; i++) {
        struct x11_window *w = &x11_windows[i];
        char title[40];
        uint32_t tl;
        int bw;
        uint32_t bg;
        if (!w->used || !w->is_frame || !w->mapped || !x11_current_ws_visible(w))
            continue;
        if (x > (int)dst.w - 180)
            return;
        tl = x11_window_title(x11_window_at(w->client_win), title, sizeof(title));
        if (tl > 16U) tl = 16U;
        bw = (int)tl * 6 + 12;
        bg = (w->client_win == x11_focus_window) ? 0xff2f5f8aU : 0xff28313cU;
        x11_fill_rect_px(dst, x, py + 4, bw, 20, bg);
        x11_text_px(dst, x + 6, py + 18, title, tl, 0xffe6edf3U);
        add_panel_hit(2, (int)w->client_win, x, py + 4, bw, 20);
        x += bw + 4;
    }
}

static void render_panel_clock(struct x11_surface dst, int py)
{
    char clockbuf[9];
    int secs = (int)(x11_time_now % 86400U);
    int hh = secs / 3600;
    int mm = (secs / 60) % 60;
    int ss = secs % 60;
    clockbuf[0] = (char)('0' + (hh / 10) % 10);
    clockbuf[1] = (char)('0' + hh % 10);
    clockbuf[2] = ':';
    clockbuf[3] = (char)('0' + mm / 10);
    clockbuf[4] = (char)('0' + mm % 10);
    clockbuf[5] = ':';
    clockbuf[6] = (char)('0' + ss / 10);
    clockbuf[7] = (char)('0' + ss % 10);
    clockbuf[8] = '\0';
    x11_text_px(dst, (int)dst.w - 8 - 8 * 6, py + 18, clockbuf, 8, 0xffd0d7deU);
}

static void render_panel(struct x11_surface dst)
{
    int py = (int)dst.h - X11_PANEL_H;
    panel_hit_count = 0;
    x11_fill_rect_px(dst, 0, py, (int)dst.w, X11_PANEL_H, 0xff161b22U);
    x11_fill_rect_px(dst, 0, py, (int)dst.w, 1, 0xff2c3643U);
    render_panel_workspaces(dst, py);
    render_panel_tasks(dst, py, 6 + X11_WORKSPACES * 30 + 8);
    render_panel_clock(dst, py);
}

static void fb_present(void)
{
    struct reunix_fb_blit blit;
    if (x11_fb_fd < 0) {
#ifdef REUNIX_SVR4
        reunix_s4_vbe_present(backbuf, x11_screen_width, x11_screen_height);
#endif
        return;
    }
    memset(&blit, 0, sizeof(blit));
    blit.x = 0;
    blit.y = 0;
    blit.width = x11_screen_width;
    blit.height = x11_screen_height;
    blit.src_stride_pixels = x11_screen_width;
    blit.pixels = backbuf;
    v7_ioctl(x11_fb_fd, REUNIX_FB_IOCTL_BLIT_RECT, &blit);
}

void x11_mark_dirty(void)
{
    x11_dirty = 1;
}

void x11_render_all(void)
{
    struct x11_surface dst;
    int order[X11_MAX_WINDOWS];
    int count;

    x11_dirty = 0;
    if (backbuf == NULL || x11_screen_width == 0U || x11_screen_height == 0U)
        return;
    dst = x11_surface_make(backbuf, x11_screen_width, x11_screen_height);
    render_background(dst);
    count = collect_window_order(order);
    for (int i = 0; i < count; i++) {
        struct x11_window *w = &x11_windows[order[i]];
        if (w->is_frame)
            render_frame_window(dst, w);
        else
            render_unmanaged_window(dst, w);
    }
    if (!x11_fullscreen_window_mapped() && !x11_external_wm &&
        !x11_dock_window_mapped()) {
        render_panel(dst);
        server_panel_shown = 1;
    } else {
        panel_hit_count = 0;
        server_panel_shown = 0;
    }
    draw_cursor(dst);
    fb_present();
}

int x11_server_panel_shown(void)
{
    return server_panel_shown;
}

static int panel_hit_find(int x, int y)
{
    for (int i = 0; i < panel_hit_count; i++) {
        if (x >= panel_hits[i].x && y >= panel_hits[i].y &&
            x < panel_hits[i].x + panel_hits[i].w &&
            y < panel_hits[i].y + panel_hits[i].h)
            return i;
    }
    return -1;
}

static void activate_task_window(uint32_t content)
{
    struct x11_window *cw = x11_window_at(content);
    struct x11_window *fr = NULL;
    if (cw != NULL && cw->frame_id != 0U)
        fr = x11_window_at(cw->frame_id);
    if (fr != NULL && fr->minimized)
        fr->minimized = 0;
    x11_focus_set(content, 1);
    if (fr != NULL)
        x11_raise_window(fr);
    else if (cw != NULL)
        x11_raise_window(cw);
}

void x11_panel_click(int x, int y)
{
    int idx = panel_hit_find(x, y);
    if (idx < 0)
        return;
    if (panel_hits[idx].kind == 1)
        x11_switch_workspace(panel_hits[idx].value);
    else if (panel_hits[idx].kind == 2)
        activate_task_window((uint32_t)panel_hits[idx].value);
}

int x11_fb_init(void)
{
    struct v7_mmap_req mreq;
    uint32_t bytes;

    x11_fb_fd = v7_open("/dev/fb0", 2);
    if (x11_fb_fd < 0 || v7_ioctl(x11_fb_fd, REUNIX_FB_IOCTL_GET_INFO, &fb_info) < 0) {
        if (x11_fb_fd >= 0) {
            v7_close(x11_fb_fd);
            x11_fb_fd = -1;
        }
        x11_screen_width = 2560U;
        x11_screen_height = 1600U;
#ifdef REUNIX_SVR4
        {
            uint32_t vw = 2560U;
            uint32_t vh = 1600U;
            if (reunix_s4_vbe_init(&vw, &vh) == 0) {
                x11_screen_width = vw;
                x11_screen_height = vh;
            }
        }
        {
            extern int reunix_s4_ps2_init(void);
            reunix_s4_ps2_init();
        }
#endif
    } else {
        x11_screen_width = fb_info.width;
        x11_screen_height = fb_info.height;
    }
    x11_pointer_x = (int32_t)(x11_screen_width / 2U);
    x11_pointer_y = (int32_t)(x11_screen_height / 2U);

    bytes = x11_screen_width * x11_screen_height * 4U;
    memset(&mreq, 0, sizeof(mreq));
    mreq.len = bytes;
    mreq.prot = V7_PROT_READ | V7_PROT_WRITE;
    mreq.flags = V7_MAP_PRIVATE | V7_MAP_ANON;
    mreq.fd = -1;
    backbuf = (uint32_t *)v7_mmap_raw(&mreq);
    if (backbuf == NULL || backbuf == (uint32_t *)(uint32_t)-1) {
        printf("FAIL Xorg: backbuf mmap failed\n");
        return -1;
    }
    backbuf_bytes = bytes;
    backbuf_mmapped = 1;
    root_image = (uint32_t *)v7_mmap_raw(&mreq);
    if (root_image == NULL || root_image == (uint32_t *)(uint32_t)-1) {
        root_image = NULL;
        root_image_bytes = 0U;
    } else {
        root_image_bytes = bytes;
        memset(root_image, 0, bytes);
        root_image_valid = 0;
    }
    x11_mouse_fd = v7_open("/dev/mouse", 0);
    x11_kbd_fd = v7_open("/dev/kbd", 0);
    return 0;
}

void x11_fb_shutdown(void)
{
    if (x11_fb_fd >= 0) {
        v7_close(x11_fb_fd);
        x11_fb_fd = -1;
    }
    if (backbuf != NULL) {
        if (backbuf_mmapped)
            v7_munmap((uint32_t)(uintptr_t)backbuf, backbuf_bytes);
        backbuf = NULL;
    }
    if (root_image != NULL) {
        v7_munmap((uint32_t)(uintptr_t)root_image, root_image_bytes);
        root_image = NULL;
        root_image_bytes = 0U;
        root_image_valid = 0;
    }
}

static int resize_backbuf(uint32_t bytes)
{
    struct v7_mmap_req mreq;
    uint32_t *nb;
    memset(&mreq, 0, sizeof(mreq));
    mreq.len = bytes;
    mreq.prot = V7_PROT_READ | V7_PROT_WRITE;
    mreq.flags = V7_MAP_PRIVATE | V7_MAP_ANON;
    mreq.fd = -1;
    nb = (uint32_t *)v7_mmap_raw(&mreq);
    if (nb == NULL || nb == (uint32_t *)(uint32_t)-1)
        return -1;
    if (backbuf != NULL)
        v7_munmap((uint32_t)(uintptr_t)backbuf, backbuf_bytes);
    backbuf = nb;
    backbuf_bytes = bytes;
    return 0;
}

int x11_fb_set_mode(uint32_t width, uint32_t height)
{
    struct reunix_fb_mode mode;
    uint32_t bytes;

    mode.width = width;
    mode.height = height;
    mode.bpp = 32U;
    if (v7_ioctl(x11_fb_fd, REUNIX_FB_IOCTL_SET_MODE, &mode) < 0)
        return -1;
    if (v7_ioctl(x11_fb_fd, REUNIX_FB_IOCTL_GET_INFO, &fb_info) < 0)
        return -1;
    bytes = fb_info.width * fb_info.height * 4U;
    if (bytes != backbuf_bytes && resize_backbuf(bytes) != 0)
        return -1;
    if (root_image != NULL && bytes != root_image_bytes) {
        struct v7_mmap_req mreq;
        uint32_t *nr;
        memset(&mreq, 0, sizeof(mreq));
        mreq.len = bytes;
        mreq.prot = V7_PROT_READ | V7_PROT_WRITE;
        mreq.flags = V7_MAP_PRIVATE | V7_MAP_ANON;
        mreq.fd = -1;
        nr = (uint32_t *)v7_mmap_raw(&mreq);
        if (nr != NULL && nr != (uint32_t *)(uint32_t)-1) {
            v7_munmap((uint32_t)(uintptr_t)root_image, root_image_bytes);
            root_image = nr;
            root_image_bytes = bytes;
            memset(root_image, 0, bytes);
            root_image_valid = 0;
        }
    }
    x11_screen_width = fb_info.width;
    x11_screen_height = fb_info.height;
    if (x11_pointer_x >= (int32_t)fb_info.width)
        x11_pointer_x = (int32_t)fb_info.width - 1;
    if (x11_pointer_y >= (int32_t)fb_info.height)
        x11_pointer_y = (int32_t)fb_info.height - 1;
    return 0;
}
