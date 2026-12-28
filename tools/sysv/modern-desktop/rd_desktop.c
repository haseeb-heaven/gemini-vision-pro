/* ReUnix project code; not part of original Research Unix V7 or AT&T System V sources. */
/* rd_desktop.c - modern ReUnix desktop: WM, panel, dock, launcher, wallpaper (Xlib/C11). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <time.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/Xatom.h>
#include <X11/keysym.h>
#include <X11/cursorfont.h>
#include <X11/extensions/shape.h>
#include "rd_ui.h"

extern int gettimeofday(struct timeval *tv, void *tz);

typedef struct {
    int icon;
    const char *title;
    const char *sub;
    const char *badge;
    int action;
} MenuDef;

static const MenuDef menu_defs[RD_NUM_ACTIONS] = {
    { ICON_FILES,    "Files",            "Browse, copy, rename, permissions",    "MODERN",   RD_ACTION_FILES },
    { ICON_EDITOR,   "Text Editor",      "Open, save, search, Ctrl shortcuts",   "MODERN",   RD_ACTION_EDITOR },
    { ICON_CALC,     "Calculator",       "Native C/Xlib calculator",             "MODERN",   RD_ACTION_CALC },
    { ICON_CLOCK,    "Clock & Calendar", "Analog clock, digital time, calendar", "MODERN",   RD_ACTION_CLOCK },
    { ICON_TERMINAL, "Terminal",         "/bin/sh on a pty (Bourne shell)",      "MODERN",   RD_ACTION_TERM2 },
    { ICON_TERMINAL, "XTerm",            "xterm on X11R5",                       "LEGACY",   RD_ACTION_TERM },
    { ICON_IMG,      "Image Viewer",     "PPM P6/P3 viewer with scaling",        "MODERN",   RD_ACTION_IMG },
    { ICON_FOLDER,   "Archive Manager",  "tar / cpio / compress listing",        "MODERN",   RD_ACTION_ARCH },
    { ICON_DISK,     "Disk Usage",       "df -k and du -sk analyzer",            "MODERN",   RD_ACTION_DISK },
    { ICON_PROC,     "System Monitor",   "CPU, memory, processes, kill",         "MODERN",   RD_ACTION_PROC },
    { ICON_SHOT,     "Take Screenshot",  "Root capture to /work/reunix/screenshots", "MODERN", RD_ACTION_SHOT },
    { ICON_SETTINGS, "Settings",         "Wallpaper, accent, fonts, display",    "MODERN",   RD_ACTION_SETTINGS },
    { ICON_PKG,      "Package Manager",  "Offline repo install/verify/rollback", "MODERN",   RD_ACTION_PKG },
    { ICON_MENU,     "Menu Editor",      "Show or hide launcher entries",        "MODERN",   RD_ACTION_MENUED },
    { ICON_INFO,     "System Info",      "OS, X server and toolkit details",     "MODERN",   RD_ACTION_INFO },
    { ICON_VI,       "AT&T vi",          "Original AT&T System V visual editor", "ORIGINAL", RD_ACTION_VI },
    { ICON_TERMINAL, "AT&T ed",          "Original AT&T System V line editor",   "ORIGINAL", RD_ACTION_ED }
};

int rd_menu_icon(int i)
{
    if (i < 0 || i >= RD_NUM_ACTIONS) return ICON_APP;
    return menu_defs[i].icon;
}

const char *rd_menu_title(int i)
{
    if (i < 0 || i >= RD_NUM_ACTIONS) return "";
    return menu_defs[i].title;
}

const char *rd_menu_badge(int i)
{
    if (i < 0 || i >= RD_NUM_ACTIONS) return "";
    return menu_defs[i].badge;
}

#define DESK_NUM_ICONS 7
#define DOCK_NUM_ICONS 6

static const int desk_icon_kind[DESK_NUM_ICONS] = {
    ICON_FILES, ICON_EDITOR, ICON_CALC, ICON_CLOCK, ICON_TERMINAL, ICON_INFO, ICON_VI
};
static const char *desk_icon_label[DESK_NUM_ICONS] = {
    "Files", "Editor", "Calculator", "Clock", "Terminal", "System Info", "AT&T vi"
};
static const int desk_icon_action[DESK_NUM_ICONS] = {
    RD_ACTION_FILES, RD_ACTION_EDITOR, RD_ACTION_CALC, RD_ACTION_CLOCK, RD_ACTION_TERM, RD_ACTION_INFO, RD_ACTION_VI
};
static const int dock_icon_kind[DOCK_NUM_ICONS] = {
    ICON_FILES, ICON_EDITOR, ICON_TERMINAL, ICON_CALC, ICON_CLOCK, ICON_INFO
};
static const int dock_icon_action[DOCK_NUM_ICONS] = {
    RD_ACTION_FILES, RD_ACTION_EDITOR, RD_ACTION_TERM2, RD_ACTION_CALC, RD_ACTION_CLOCK, RD_ACTION_INFO
};

#define MENU_W 360
#define MENU_H (58 + RD_NUM_ACTIONS * 52 + 12)
#define DOCK_W 364
#define DOCK_H 62

static int ignore_xerr(Display *d, XErrorEvent *e)
{
    (void)d;
    (void)e;
    return 0;
}

static unsigned long bg_pixel(const RApp *a)
{
    int bin = ((RD_R(C_BG_DARK) >> 3) << 10) |
              ((RD_G(C_BG_DARK) >> 3) << 5) |
              (RD_B(C_BG_DARK) >> 3);
    return a->pal_pix[a->lut[bin]];
}

/* 16x16 arrow pointer, white arrow with a black outline (hot spot 0,0). */
static const char pointer_bits[32] = {
    (char)0x80, 0x00, (char)0xc0, 0x00, (char)0xa0, 0x00, (char)0x90, 0x00,
    (char)0x88, 0x00, (char)0x84, 0x00, (char)0x82, 0x00, (char)0x81, 0x00,
    (char)0x80, (char)0x80, (char)0x80, 0x40, (char)0x83, (char)0xf0, (char)0x84, 0x20,
    (char)0x88, 0x20, (char)0x90, 0x20, (char)0xa0, 0x20, (char)0xc0, 0x20
};
static const char pointer_mask[32] = {
    (char)0xe0, 0x00, (char)0xf0, 0x00, (char)0xf8, 0x00, (char)0xfc, 0x00,
    (char)0xfe, 0x00, (char)0xdf, 0x00, (char)0xcf, (char)0x80, (char)0xc7, (char)0xc0,
    (char)0xc3, (char)0xe0, (char)0xc7, (char)0xf8, (char)0xcf, (char)0xf8, (char)0xdf, (char)0xf8,
    (char)0xfe, 0x70, (char)0xfc, 0x70, (char)0xf8, 0x70, (char)0xf0, 0x70
};

static Cursor make_pointer(Display *dpy)
{
    Pixmap pm;
    Pixmap mk;
    XColor fg;
    XColor bg;
    Cursor cur;
    cur = XCreateFontCursor(dpy, XC_left_ptr);
    if (cur) return cur;
    pm = XCreateBitmapFromData(dpy, DefaultRootWindow(dpy), pointer_bits, 16, 16);
    mk = XCreateBitmapFromData(dpy, DefaultRootWindow(dpy), pointer_mask, 16, 16);
    memset(&fg, 0, sizeof(fg));
    memset(&bg, 0, sizeof(bg));
    fg.pixel = WhitePixel(dpy, DefaultScreen(dpy));
    bg.pixel = BlackPixel(dpy, DefaultScreen(dpy));
    cur = XCreatePixmapCursor(dpy, pm, mk, &fg, &bg, 0, 0);
    XFreePixmap(dpy, pm);
    XFreePixmap(dpy, mk);
    return cur;
}

static void define_pointer(const Desktop *dt, Window win)
{
    if (dt->pointer) XDefineCursor(dt->g.dpy, win, dt->pointer);
}

long rd_now_ms(void)
{
    struct timeval tv;
    gettimeofday(&tv, 0);
    return (long)tv.tv_sec * 1000L + (long)tv.tv_usec / 1000L;
}

void rd_format_size(long sz, char *out, int outsz)
{
    if (outsz <= 0) return;
    if (sz >= 1024L * 1024L) snprintf(out, (size_t)outsz, "%ld MB", sz / (1024L * 1024L));
    else if (sz >= 1024L) snprintf(out, (size_t)outsz, "%ld KB", sz / 1024L);
    else snprintf(out, (size_t)outsz, "%ld B", sz);
}

static int find_client(const Desktop *dt, Window win)
{
    int i;
    for (i = 0; i < RD_MAX_WINS; i++) /* NOSONAR */
        if (dt->wins[i].used && dt->wins[i].client == win) return i;
    return -1;
}

static int find_frame(const Desktop *dt, Window win)
{
    int i;
    for (i = 0; i < RD_MAX_WINS; i++) /* NOSONAR */
        if (dt->wins[i].used && dt->wins[i].frame == win) return i;
    return -1;
}

static int win_alloc(const Desktop *dt)
{
    int i;
    for (i = 0; i < RD_MAX_WINS; i++) /* NOSONAR */
        if (!dt->wins[i].used) return i;
    return -1;
}

void rd_raise_overlays(Desktop *dt)
{
    Display *dpy = dt->g.dpy;
    XRaiseWindow(dpy, dt->panel_win);
    if (dt->dock_win) XRaiseWindow(dpy, dt->dock_win);
    if (dt->menu_open && dt->menu_win) XRaiseWindow(dpy, dt->menu_win);
    XFlush(dpy);
}

static void shape_round(Desktop *dt, Window win, int w, int h, int r)
{
    Display *dpy = dt->g.dpy;
    Pixmap pm;
    GC gc;
    XGCValues gv;
    int angle = 90 * 64;
    if (w < 4 || h < 4) return;
    if (r * 2 > w) r = w / 2;
    if (r * 2 > h) r = h / 2;
    pm = XCreatePixmap(dpy, dt->g.root, (unsigned int)w, (unsigned int)h, 1);
    gc = XCreateGC(dpy, pm, 0, &gv);
    XSetForeground(dpy, gc, 0);
    XFillRectangle(dpy, pm, gc, 0, 0, (unsigned int)w, (unsigned int)h);
    XSetForeground(dpy, gc, 1);
    XFillRectangle(dpy, pm, gc, r, 0, (unsigned int)(w - 2 * r), (unsigned int)h);
    XFillRectangle(dpy, pm, gc, 0, r, (unsigned int)w, (unsigned int)(h - 2 * r));
    XFillArc(dpy, pm, gc, 0, 0, (unsigned int)(2 * r), (unsigned int)(2 * r), 90 * 64, angle);
    XFillArc(dpy, pm, gc, w - 2 * r, 0, (unsigned int)(2 * r), (unsigned int)(2 * r), 0, angle);
    XFillArc(dpy, pm, gc, w - 2 * r, h - 2 * r, (unsigned int)(2 * r), (unsigned int)(2 * r), 270 * 64, angle);
    XFillArc(dpy, pm, gc, 0, h - 2 * r, (unsigned int)(2 * r), (unsigned int)(2 * r), 180 * 64, angle);
    XShapeCombineMask(dpy, win, ShapeBounding, 0, 0, pm, ShapeSet);
    XFreeGC(dpy, gc);
    XFreePixmap(dpy, pm);
}

static int app_icon(int app)
{
    if (app == RD_APP_FILES) return ICON_FILES;
    if (app == RD_APP_EDITOR) return ICON_EDITOR;
    if (app == RD_APP_INFO) return ICON_INFO;
    if (app == RD_APP_CALC) return ICON_CALC;
    if (app == RD_APP_CLOCK) return ICON_CLOCK;
    if (app == RD_APP_PROC) return ICON_PROC;
    if (app == RD_APP_TERM2) return ICON_TERMINAL;
    if (app == RD_APP_IMG) return ICON_IMG;
    if (app == RD_APP_ARCH) return ICON_FOLDER;
    if (app == RD_APP_DISK) return ICON_DISK;
    if (app == RD_APP_SETTINGS) return ICON_SETTINGS;
    if (app == RD_APP_PKG) return ICON_PKG;
    if (app == RD_APP_MENUED) return ICON_MENU;
    return ICON_TERMINAL;
}

static int action_app(int action)
{
    switch (action) {
    case RD_ACTION_FILES: return RD_APP_FILES;
    case RD_ACTION_EDITOR: return RD_APP_EDITOR;
    case RD_ACTION_INFO: return RD_APP_INFO;
    case RD_ACTION_CALC: return RD_APP_CALC;
    case RD_ACTION_CLOCK: return RD_APP_CLOCK;
    case RD_ACTION_PROC: return RD_APP_PROC;
    case RD_ACTION_TERM2: return RD_APP_TERM2;
    case RD_ACTION_IMG: return RD_APP_IMG;
    case RD_ACTION_ARCH: return RD_APP_ARCH;
    case RD_ACTION_DISK: return RD_APP_DISK;
    case RD_ACTION_SETTINGS: return RD_APP_SETTINGS;
    case RD_ACTION_PKG: return RD_APP_PKG;
    case RD_ACTION_MENUED: return RD_APP_MENUED;
    default: break;
    }
    return -1;
}

rd_color rd_accent_color(const Desktop *dt)
{
    if (dt->accent == 1) return RD_RGB(52, 211, 153);
    if (dt->accent == 2) return RD_RGB(251, 191, 36);
    return RD_RGB(96, 165, 250);
}

rd_color rd_accent2_color(const Desktop *dt)
{
    if (dt->accent == 1) return RD_RGB(16, 185, 129);
    if (dt->accent == 2) return RD_RGB(217, 119, 6);
    return RD_RGB(59, 130, 246);
}

static rd_color badge_color(const char *b)
{
    if (strcmp(b, "ORIGINAL") == 0) return RD_RGB(120, 72, 20);
    if (strcmp(b, "LEGACY") == 0) return RD_RGB(48, 56, 72);
    return RD_RGB(30, 64, 120);
}

static void draw_titlebar(Desktop *dt, int idx)
{
    Win *w = &dt->wins[idx];
    RApp *a = &dt->g;
    int active = (dt->focus == idx);
    int cx_close = w->w - 22;
    int cx_max = w->w - 46;
    int cx_min = w->w - 70;
    int cy = RD_TITLE_H / 2;
    rd_color top;
    rd_color bot;
    if (!w->used) return;
    cv_resize(&w->title_cv, w->w, RD_TITLE_H);
    top = active ? RD_RGB(43, 56, 82) : RD_RGB(32, 41, 57);
    bot = active ? RD_RGB(30, 40, 60) : RD_RGB(23, 30, 44);
    cv_round_rect_grad(&w->title_cv, 0, 0, w->w, RD_TITLE_H + 4, 10, top, bot);
    if (active) cv_fill_rect_alpha(&w->title_cv, 0, RD_TITLE_H - 2, w->w, 2, C_ACCENT, 220);
    else cv_fill_rect(&w->title_cv, 0, RD_TITLE_H - 1, w->w, 1, C_BORDER);
    cv_draw_icon(&w->title_cv, app_icon(w->app), 12, 8, 18);
    rd_text_draw(&w->title_cv, a, active ? RD_FONT_TITLE : RD_FONT_BOLD, 38, 22, w->title,
                 active ? C_TEXT : RD_RGB(190, 202, 218), 255);
    /* close button */
    cv_circle(&w->title_cv, cx_close, cy, 7, active ? C_RED : RD_RGB(130, 74, 74));
    cv_line_alpha(&w->title_cv, cx_close - 3, cy - 3, cx_close + 3, cy + 3, 2, RD_RGB(40, 20, 20), 230);
    cv_line_alpha(&w->title_cv, cx_close - 3, cy + 3, cx_close + 3, cy - 3, 2, RD_RGB(40, 20, 20), 230);
    cv_circle(&w->title_cv, cx_max, cy, 7, active ? C_GREEN : RD_RGB(74, 122, 98));
    cv_round_rect_border(&w->title_cv, cx_max - 4, cy - 4, 8, 8, 2, RD_RGB(20, 40, 30), 230, 1);
    cv_circle(&w->title_cv, cx_min, cy, 7, active ? C_YELLOW : RD_RGB(126, 106, 62));
    cv_line_alpha(&w->title_cv, cx_min - 4, cy, cx_min + 4, cy, 2, RD_RGB(40, 32, 10), 230);
    rd_present(a, w->frame, &w->title_cv);
}

void rd_draw_titlebar(Desktop *dt, int idx)
{
    draw_titlebar(dt, idx);
}

void rd_draw_panel(Desktop *dt) /* NOSONAR */
{
    RApp *a = &dt->g;
    Canvas *c = &dt->panel_cv;
    int i;
    int x;
    time_t now;
    struct tm tmv;
    const struct tm *tm;
    char tbuf[16];
    char dbuf[32];
    cv_resize(c, dt->W, RD_PANEL_H);
    cv_fill_rect_grad(c, 0, 0, dt->W, RD_PANEL_H, C_PANEL_TOP, C_PANEL_BOT);
    cv_fill_rect(c, 0, RD_PANEL_H - 1, dt->W, 1, C_BORDER);

    cv_draw_icon(c, ICON_APP, 10, 7, 24);
    rd_text_draw(c, a, RD_FONT_TITLE, 42, 25, "ReUnix", C_TEXT, 255);

    dt->menu_btn_x = 110;
    dt->menu_btn_y = 6;
    dt->menu_btn_w = 126;
    dt->menu_btn_h = 26;
    if (dt->panel_hover == -1) cv_round_rect_alpha(c, dt->menu_btn_x, dt->menu_btn_y, dt->menu_btn_w, dt->menu_btn_h, 8, C_ACCENT2, 110);
    else cv_round_rect_alpha(c, dt->menu_btn_x, dt->menu_btn_y, dt->menu_btn_w, dt->menu_btn_h, 8, C_SURFACE2, 220);
    cv_round_rect_border(c, dt->menu_btn_x, dt->menu_btn_y, dt->menu_btn_w, dt->menu_btn_h, 8, C_BORDER, 200, 1);
    cv_draw_icon(c, ICON_MENU, dt->menu_btn_x + 9, dt->menu_btn_y + 6, 14);
    rd_text_draw(c, a, RD_FONT_BOLD, dt->menu_btn_x + 30, dt->menu_btn_y + 17, "Applications", C_TEXT, 255);

    dt->task_count = 0;
    x = 250;
    for (i = 0; i < RD_MAX_WINS; i++) { /* NOSONAR */
        const Win *w = &dt->wins[i];
        int tw = 148;
        int maxx = dt->W - 190;
        int active;
        char label[24];
        if (!w->used) continue;
        if (w->ws != dt->workspace) continue;
        if (x + tw > maxx) break;
        active = (dt->focus == i);
        if (dt->panel_hover == dt->task_count)
            cv_round_rect_alpha(c, x, 6, tw, 26, 8, C_ACCENT2, active ? 170 : 90);
        else
            cv_round_rect_alpha(c, x, 6, tw, 26, 8, active ? RD_RGB(34, 52, 86) : C_SURFACE, 255);
        cv_round_rect_border(c, x, 6, tw, 26, 8, active ? C_ACCENT : C_BORDER, 200, 1);
        cv_draw_icon(c, app_icon(w->app), x + 7, 12, 14);
        strncpy(label, w->title, 20);
        label[20] = 0;
        rd_text_draw(c, a, RD_FONT_SMALL, x + 26, 23, label, active ? C_TEXT : C_MUTED, 255);
        dt->task_x[dt->task_count] = x;
        dt->task_w[dt->task_count] = tw;
        dt->task_win[dt->task_count] = i;
        dt->task_count++;
        x += tw + 6;
    }

    now = time(0);
    rd_localtime(now, &tmv);
    tm = &tmv;
    snprintf(tbuf, sizeof(tbuf), "%02d:%02d", tm->tm_hour, tm->tm_min);
    strftime(dbuf, sizeof(dbuf), "%a %d %b", tm);
    {
        int tw = rd_text_width(a, RD_FONT_TITLE, tbuf);
        int dw = rd_text_width(a, RD_FONT_SMALL, dbuf);
        int tx = dt->W - 16 - tw;
        int dx = tx - 16 - dw;
        int wi;
        int wx0 = dt->W - 340;
        rd_text_draw(c, a, RD_FONT_TITLE, tx, 25, tbuf, C_TEXT, 255);
        rd_text_draw(c, a, RD_FONT_SMALL, dx, 24, dbuf, C_MUTED, 255);
        cv_circle(c, dx - 12, 19, 3, C_GREEN);
        for (wi = 0; wi < RD_MAX_WORKSPACES; wi++) { /* NOSONAR */
            int bx = wx0 + wi * 30;
            dt->ws_x[wi] = bx;
            if (wi == dt->workspace) cv_round_rect(c, bx, 7, 26, 24, 6, rd_accent2_color(dt));
            else cv_round_rect(c, bx, 7, 26, 24, 6, C_SURFACE2);
            cv_round_rect_border(c, bx, 7, 26, 24, 6, dt->panel_hover == 100 + wi ? rd_accent_color(dt) : C_BORDER, 200, 1);
            snprintf(tbuf, sizeof(tbuf), "%d", wi + 1);
            rd_text_draw_center(c, a, RD_FONT_SMALL, bx + 13, 24, tbuf, C_TEXT, 255);
        }
    }
    rd_present(a, dt->panel_win, c);
}

void rd_draw_dock(Desktop *dt)
{
    RApp *a = &dt->g;
    Canvas *c = &dt->dock_cv;
    int i;
    if (c->w != DOCK_W || c->h != DOCK_H) cv_resize(c, DOCK_W, DOCK_H);
    cv_round_rect_grad(c, 0, 0, DOCK_W, DOCK_H, 18, RD_RGB(26, 35, 52), RD_RGB(15, 21, 33));
    cv_round_rect_border(c, 0, 0, DOCK_W, DOCK_H, 18, C_BORDER, 230, 1);
    for (i = 0; i < DOCK_NUM_ICONS; i++) { /* NOSONAR */
        int bx = 16 + i * 56;
        int by = 13;
        int active = 0;
        int j;
        int want = action_app(dock_icon_action[i]);
        if (dt->dock_hover == i) cv_round_rect_alpha(c, bx - 3, by - 3, 40, 40, 10, C_ACCENT2, 110);
        cv_draw_icon(c, dock_icon_kind[i], bx + 2, by + 2, 30);
        for (j = 0; j < RD_MAX_WINS; j++) { /* NOSONAR */
            const Win *w = &dt->wins[j];
            if (w->used && w->app == want) active = 1;
        }
        if (active) cv_circle(c, bx + 17, DOCK_H - 5, 2, C_ACCENT);
    }
    rd_present(a, dt->dock_win, c);
}

int rd_menu_visible_count(const Desktop *dt)
{
    int i;
    int n = 0;
    for (i = 0; i < RD_NUM_ACTIONS; i++) { /* NOSONAR */
        if (!dt->menu_hidden[i]) n++;
    }
    return n;
}

static int menu_visible_at(const Desktop *dt, int row)
{
    int i;
    int n = 0;
    for (i = 0; i < RD_NUM_ACTIONS; i++) { /* NOSONAR */
        if (dt->menu_hidden[i]) continue;
        if (n == row) return i;
        n++;
    }
    return -1;
}

void rd_draw_menu(Desktop *dt)
{
    RApp *a = &dt->g;
    Canvas *c = &dt->menu_cv;
    int h = MENU_H;
    cv_resize(c, MENU_W, h);
    cv_round_rect_grad(c, 0, 0, MENU_W, h, 14, RD_RGB(25, 34, 51), RD_RGB(14, 20, 31));
    cv_round_rect_border(c, 0, 0, MENU_W, h, 14, C_BORDER, 255, 1);
    rd_text_draw(c, a, RD_FONT_BOLD, 18, 26, "Applications", C_TEXT, 255);
    rd_text_draw(c, a, RD_FONT_SMALL, MENU_W - 18 - rd_text_width(a, RD_FONT_SMALL, "ReUnix Desktop 1.0 Preview"), 26,
                 "ReUnix Desktop 1.0 Preview", C_DIM, 255);
    cv_fill_rect(c, 14, 42, MENU_W - 28, 1, C_BORDER);
    {
        int row = 0;
        int i;
        for (i = 0; i < RD_NUM_ACTIONS; i++) { /* NOSONAR */
            int y;
            if (dt->menu_hidden[i]) continue;
            y = 54 + row * 52;
            if (dt->menu_hover == row) {
                cv_round_rect_alpha(c, 8, y, MENU_W - 16, 46, 10, rd_accent2_color(dt), 105);
                cv_round_rect_border(c, 8, y, MENU_W - 16, 46, 10, rd_accent_color(dt), 170, 1);
            } else {
                cv_round_rect_alpha(c, 8, y, MENU_W - 16, 46, 10, RD_RGB(28, 38, 56), 150);
            }
            cv_draw_icon(c, menu_defs[i].icon, 16, y + 8, 30);
            rd_text_draw(c, a, RD_FONT_BOLD, 58, y + 20, menu_defs[i].title, C_TEXT, 255);
            rd_text_draw(c, a, RD_FONT_SMALL, 58, y + 37, menu_defs[i].sub, C_MUTED, 255);
            {
                const char *b = menu_defs[i].badge;
                int bw = rd_text_width(a, RD_FONT_SMALL, b) + 14;
                rd_color bc = badge_color(b);
                cv_round_rect_alpha(c, MENU_W - 18 - bw, y + 14, bw, 18, 9, bc, 255);
                rd_text_draw_center(c, a, RD_FONT_SMALL, MENU_W - 18 - bw / 2, y + 27, b, C_TEXT, 255);
            }
            row++;
        }
    }
    rd_present(a, dt->menu_win, c);
    dt->menu_cache_ready = 1;
    dt->menu_baked_hover = dt->menu_hover;
}

static void show_menu(Desktop *dt)
{
    dt->menu_open = 1;
    dt->menu_hover = -1;
    dt->menu_hover_dirty = 0;
    XMoveWindow(dt->g.dpy, dt->menu_win, 8, RD_PANEL_H + 2);
    XMapRaised(dt->g.dpy, dt->menu_win);
    XSync(dt->g.dpy, False);
    if (dt->menu_cache_ready && dt->menu_baked_hover == dt->menu_hover) {
        rd_present(&dt->g, dt->menu_win, &dt->menu_cv);
    } else {
        rd_draw_menu(dt);
    }
}

static void hide_menu(Desktop *dt)
{
    if (!dt->menu_open) return;
    dt->menu_open = 0;
    if (dt->menu_hover != -1) {
        dt->menu_hover = -1;
        dt->menu_hover_dirty = 1;
    }
    if (dt->menu_baked_hover != -1) dt->menu_hover_dirty = 1;
    XUnmapWindow(dt->g.dpy, dt->menu_win);
    XFlush(dt->g.dpy);
}

static void setup_frame(Desktop *dt, int idx, int cw, int ch, int x, int y)
{
    Win *w = &dt->wins[idx];
    Display *dpy = dt->g.dpy;
    XSetWindowAttributes swa;
    unsigned long mask;
    if (x < 0) x = 0;
    if (y < RD_PANEL_H) y = RD_PANEL_H;
    if (x + cw + 2 * RD_BORDER > dt->W) x = dt->W - cw - 2 * RD_BORDER;
    if (x < 0) x = 0;
    if (y + ch + RD_TITLE_H + RD_BORDER > dt->H) y = dt->H - ch - RD_TITLE_H - RD_BORDER;
    if (y < RD_PANEL_H) y = RD_PANEL_H;
    w->ws = dt->workspace;
    w->cw = cw;
    w->ch = ch;
    w->w = cw + 2 * RD_BORDER;
    w->h = ch + RD_TITLE_H + RD_BORDER;
    w->x = x;
    w->y = y;
    memset(&swa, 0, sizeof(swa));
    swa.background_pixel = bg_pixel(&dt->g);
    swa.event_mask = ExposureMask | ButtonPressMask | ButtonReleaseMask | PointerMotionMask |
                     SubstructureNotifyMask | EnterWindowMask | LeaveWindowMask | FocusChangeMask;
    mask = CWBackPixel | CWEventMask;
    w->frame = XCreateWindow(dpy, dt->g.root, x, y, (unsigned int)w->w, (unsigned int)w->h, 0,
                             CopyFromParent, InputOutput, CopyFromParent, mask, &swa);
    define_pointer(dt, w->frame);
    if (w->client) define_pointer(dt, w->client);
    w->mapping = 1;
    XReparentWindow(dpy, w->client, w->frame, RD_BORDER, RD_TITLE_H);
    if (!w->internal) {
        XSelectInput(dpy, w->client, StructureNotifyMask | PropertyChangeMask | ButtonPressMask);
    }
    shape_round(dt, w->frame, w->w, w->h, 10);
    XMapWindow(dpy, w->frame);
    XMapWindow(dpy, w->client);
    w->mapping = 0;
    if (!w->title_cv.rgb) cv_init(&w->title_cv, w->w, RD_TITLE_H);
    draw_titlebar(dt, idx);
    rd_raise_overlays(dt);
    rd_draw_panel(dt);
    rd_draw_dock(dt);
}

static void focus_win(Desktop *dt, int idx)
{
    int old = dt->focus;
    int i;
    Display *dpy = dt->g.dpy;
    if (idx >= 0 && !dt->wins[idx].used) idx = -1;
    if (idx == old) {
        if (idx >= 0) {
            XRaiseWindow(dpy, dt->wins[idx].frame);
            rd_raise_overlays(dt);
        }
        return;
    }
    dt->focus = idx;
    if (idx >= 0) {
        Win *w = &dt->wins[idx];
        if (w->minimized) { w->minimized = 0; XMapWindow(dpy, w->frame); }
        XRaiseWindow(dpy, w->frame);
        XSetInputFocus(dpy, w->client, RevertToPointerRoot, CurrentTime);
        rd_raise_overlays(dt);
    } else {
        for (i = 0; i < RD_MAX_WINS; i++) /* NOSONAR */
            if (dt->wins[i].used && !dt->wins[i].minimized) { focus_win(dt, i); return; }
    }
    if (old >= 0 && dt->wins[old].used) draw_titlebar(dt, old);
    if (idx >= 0) draw_titlebar(dt, idx);
    rd_draw_panel(dt);
    rd_draw_dock(dt);
    XFlush(dpy);
}

static void apply_workspace(Desktop *dt)
{
    int i;
    Display *dpy = dt->g.dpy;
    for (i = 0; i < RD_MAX_WINS; i++) { /* NOSONAR */
        Win *w = &dt->wins[i];
        if (!w->used || !w->frame) continue;
        if (w->ws == dt->workspace) {
            if (!w->minimized) XMapWindow(dpy, w->frame);
        } else {
            XUnmapWindow(dpy, w->frame);
        }
    }
    dt->focus = -1;
    XFlush(dpy);
    rd_draw_panel(dt);
    rd_draw_dock(dt);
}

static void switch_workspace(Desktop *dt, int ws)
{
    if (ws < 0) ws = RD_MAX_WORKSPACES - 1;
    if (ws >= RD_MAX_WORKSPACES) ws = 0;
    if (ws == dt->workspace) return;
    dt->workspace = ws;
    apply_workspace(dt);
    {
        char msg[64];
        snprintf(msg, sizeof(msg), "Workspace %d of %d", ws + 1, RD_MAX_WORKSPACES);
        rd_notify(dt, msg);
    }
}

static void resize_frame(Desktop *dt, int idx, int cw, int ch)
{
    Win *w = &dt->wins[idx];
    Display *dpy = dt->g.dpy;
    if (cw < 300) cw = 300;
    if (ch < 180) ch = 180;
    w->ws = dt->workspace;
    w->cw = cw;
    w->ch = ch;
    w->w = cw + 2 * RD_BORDER;
    w->h = ch + RD_TITLE_H + RD_BORDER;
    XMoveResizeWindow(dpy, w->frame, w->x, w->y, (unsigned int)w->w, (unsigned int)w->h);
    XMoveResizeWindow(dpy, w->client, RD_BORDER, RD_TITLE_H, (unsigned int)cw, (unsigned int)ch);
    shape_round(dt, w->frame, w->w, w->h, 10);
    draw_titlebar(dt, idx);
    if (w->internal) rd_win_redraw(dt, idx);
}

void rd_win_redraw(Desktop *dt, int idx)
{
    const Win *w = &dt->wins[idx];
    if (!w->used || !w->internal) return;
    if (w->app == RD_APP_FILES) app_files_draw(dt, idx);
    else if (w->app == RD_APP_EDITOR) app_editor_draw(dt, idx);
    else if (w->app == RD_APP_INFO) app_info_draw(dt, idx);
    else if (w->app == RD_APP_CALC) app_calc_draw(dt, idx);
    else if (w->app == RD_APP_CLOCK) app_clock_draw(dt, idx);
    else if (w->app == RD_APP_PROC) app_proc_draw(dt, idx);
    else if (w->app == RD_APP_TERM2) app_term_draw(dt, idx);
    else if (w->app == RD_APP_IMG) app_img_draw(dt, idx);
    else if (w->app == RD_APP_ARCH) app_arch_draw(dt, idx);
    else if (w->app == RD_APP_DISK) app_disk_draw(dt, idx);
    else if (w->app == RD_APP_SETTINGS) app_settings_draw(dt, idx);
    else if (w->app == RD_APP_PKG) app_pkg_draw(dt, idx);
    else if (w->app == RD_APP_MENUED) app_menu_ed_draw(dt, idx);
}

static void remove_win(Desktop *dt, int idx)
{
    Win *w = &dt->wins[idx];
    Display *dpy = dt->g.dpy;
    int oldfocus = dt->focus;
    if (!w->used) return;
    w->used = 0;
    if (!w->internal && w->client) {
        XKillClient(dpy, w->client);
    }
    if (w->frame) {
        XDestroyWindow(dpy, w->frame);
    } else if (w->client) {
        XDestroyWindow(dpy, w->client);
    }
    if (w->app == RD_APP_TERM2) app_term_close(w);
    w->frame = 0;
    w->client = 0;
    cv_free(&w->cv);
    cv_free(&w->title_cv);
    if (oldfocus == idx) {
        dt->focus = -1;
        focus_win(dt, -1);
    }
    rd_draw_panel(dt);
    rd_draw_dock(dt);
}

static void close_win(Desktop *dt, int idx)
{
    Win *w = &dt->wins[idx];
    Display *dpy = dt->g.dpy;
    if (!w->used) return;
    if (!w->internal) {
        Atom prot = XInternAtom(dpy, "WM_PROTOCOLS", False);
        Atom del = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
        XEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.xclient.type = ClientMessage;
        ev.xclient.window = w->client;
        ev.xclient.message_type = prot;
        ev.xclient.format = 32;
        ev.xclient.data.l[0] = (long)del;
        ev.xclient.data.l[1] = CurrentTime;
        XSendEvent(dpy, w->client, False, NoEventMask, &ev);
        XFlush(dpy);
        return;
    }
    remove_win(dt, idx);
}

static void minimize_win(Desktop *dt, int idx)
{
    Win *w = &dt->wins[idx];
    if (!w->used || w->minimized) return;
    w->ignore_unmap = 1;
    XUnmapWindow(dt->g.dpy, w->frame);
    w->minimized = 1;
    w->ignore_unmap = 0;
    if (dt->focus == idx) {
        dt->focus = -1;
        focus_win(dt, -1);
    }
    rd_draw_panel(dt);
    rd_draw_dock(dt);
}

static void maximize_toggle(Desktop *dt, int idx)
{
    Win *w = &dt->wins[idx];
    if (!w->used) return;
    if (!w->maximized) {
        w->rx = w->x; w->ry = w->y; w->rw = w->cw; w->rh = w->ch;
        w->maximized = 1;
        w->x = 0;
        w->y = RD_PANEL_H;
        resize_frame(dt, idx, dt->W - 2 * RD_BORDER, dt->H - RD_PANEL_H - RD_TITLE_H - RD_BORDER);
    } else {
        w->maximized = 0;
        w->x = w->rx; w->y = w->ry;
        XMoveWindow(dt->g.dpy, w->frame, w->x, w->y);
        resize_frame(dt, idx, w->rw, w->rh);
    }
    focus_win(dt, idx);
}

static int create_internal(Desktop *dt, int app, const char *title, int cw, int ch, int x, int y)
{
    int idx = win_alloc(dt);
    Win *w;
    Display *dpy = dt->g.dpy;
    XSetWindowAttributes swa;
    unsigned long mask;
    if (idx < 0) return -1;
    w = &dt->wins[idx];
    memset(w, 0, sizeof(*w));
    w->used = 1;
    w->internal = 1;
    w->app = app;
    strncpy(w->title, title, sizeof(w->title) - 1);
    w->cw = cw;
    w->ch = ch;
    cv_init(&w->cv, cw, ch);
    memset(&swa, 0, sizeof(swa));
    swa.background_pixel = bg_pixel(&dt->g);
    swa.event_mask = ExposureMask | KeyPressMask | ButtonPressMask | ButtonReleaseMask |
                     PointerMotionMask | StructureNotifyMask;
    mask = CWBackPixel | CWEventMask;
    w->client = XCreateWindow(dpy, dt->g.root, x, y, (unsigned int)cw, (unsigned int)ch, 0,
                              CopyFromParent, InputOutput, CopyFromParent, mask, &swa);
    if (app == RD_APP_FILES) app_files_init(w);
    else if (app == RD_APP_EDITOR) app_editor_init(w);
    else if (app == RD_APP_CALC) app_calc_init(w);
    else if (app == RD_APP_CLOCK) app_clock_init(w);
    else if (app == RD_APP_PROC) app_proc_init(w);
    else if (app == RD_APP_TERM2) app_term_init(w);
    else if (app == RD_APP_IMG) app_img_init(w);
    else if (app == RD_APP_ARCH) app_arch_init(w);
    else if (app == RD_APP_DISK) app_disk_init(w);
    else if (app == RD_APP_SETTINGS) app_settings_init(w);
    else if (app == RD_APP_PKG) app_pkg_init(w);
    else if (app == RD_APP_MENUED) app_menu_ed_init(w);
    setup_frame(dt, idx, cw, ch, x, y);
    rd_win_redraw(dt, idx);
    focus_win(dt, idx);
    return idx;
}

static void spawn_xterm(const Desktop *dt, const char *title, const char *geom, const char *cmd, const char *arg)
{
    pid_t pid = fork();
    if (pid == 0) {
        char disp[64];
        if (DisplayString(dt->g.dpy)) {
            strncpy(disp, DisplayString(dt->g.dpy), sizeof(disp) - 1);
            disp[sizeof(disp) - 1] = 0;
            setenv("DISPLAY", disp, 1);
        }
        if (cmd) {
            execl("/usr/X/bin/xterm", "xterm", "-T", title, "-geometry", geom, "-e", cmd, arg, (char *)0);
        } else {
            execl("/usr/X/bin/xterm", "xterm", "-T", title, "-geometry", geom, (char *)0);
        }
        _exit(127);
    }
}

int rd_launch_app(Desktop *dt, int action)
{
    int i;
    int idx;
    int want = action_app(action);
    if (want >= 0) {
        for (i = 0; i < RD_MAX_WINS; i++) { /* NOSONAR */
            Win *w = &dt->wins[i];
            if (w->used && w->app == want) { focus_win(dt, i); return i; }
        }
    }
    switch (action) {
    case RD_ACTION_FILES:
        idx = create_internal(dt, RD_APP_FILES, "ReUnix Files", 740, 460, 70, 76);
        return idx;
    case RD_ACTION_EDITOR:
        idx = create_internal(dt, RD_APP_EDITOR, "ReUnix Editor - notes.txt", 640, 440, 280, 150);
        return idx;
    case RD_ACTION_CALC:
        idx = create_internal(dt, RD_APP_CALC, "ReUnix Calculator", 340, 440, 520, 180);
        return idx;
    case RD_ACTION_CLOCK:
        idx = create_internal(dt, RD_APP_CLOCK, "Clock & Calendar - ReUnix", 480, 600, 560, 62);
        return idx;
    case RD_ACTION_PROC:
        idx = create_internal(dt, RD_APP_PROC, "System Monitor - ReUnix", 760, 520, 420, 150);
        return idx;
    case RD_ACTION_TERM2:
        idx = create_internal(dt, RD_APP_TERM2, "Terminal - /bin/sh (AT&T Bourne shell)", 780, 460, 300, 120);
        return idx;
    case RD_ACTION_IMG:
        idx = create_internal(dt, RD_APP_IMG, "Image Viewer - ReUnix", 800, 560, 330, 110);
        return idx;
    case RD_ACTION_ARCH:
        idx = create_internal(dt, RD_APP_ARCH, "Archive Manager - ReUnix", 760, 480, 400, 140);
        if (idx >= 0 && dt->arch_req[0]) {
            strncpy(dt->wins[idx].arch_path, dt->arch_req, sizeof(dt->wins[idx].arch_path) - 1);
            dt->wins[idx].arch_path[sizeof(dt->wins[idx].arch_path) - 1] = 0;
            dt->arch_req[0] = 0;
            app_arch_refresh(dt, idx);
        }
        return idx;
    case RD_ACTION_DISK:
        idx = create_internal(dt, RD_APP_DISK, "Disk Usage - ReUnix", 720, 460, 400, 140);
        return idx;
    case RD_ACTION_SETTINGS:
        idx = create_internal(dt, RD_APP_SETTINGS, "Settings - ReUnix Desktop", 620, 470, 420, 130);
        return idx;
    case RD_ACTION_PKG:
        idx = create_internal(dt, RD_APP_PKG, "Package Manager - ReUnix", 760, 460, 380, 130);
        return idx;
    case RD_ACTION_MENUED:
        idx = create_internal(dt, RD_APP_MENUED, "Menu Editor - ReUnix", 620, 640, 380, 60);
        return idx;
    case RD_ACTION_SHOT:
        rd_screenshot(dt);
        return 0;
    case RD_ACTION_INFO:
        idx = create_internal(dt, RD_APP_INFO, "System Info - ReUnix Desktop", 640, 470, 600, 430);
        return idx;
    case RD_ACTION_TERM:
        spawn_xterm(dt, "Terminal - xterm (X11R5)", "86x24", 0, 0);
        return 0;
    case RD_ACTION_VI:
        spawn_xterm(dt, "vi [ORIGINAL] - AT&T System V", "90x24", "/usr/bin/vi", "/work/reunix/welcome.txt");
        return 0;
    case RD_ACTION_ED:
        spawn_xterm(dt, "ed [ORIGINAL] - AT&T System V", "90x24", "/usr/bin/ed", "/work/reunix/welcome.txt");
        return 0;
    }
    return -1;
}

static int clamp_byte(int v)
{
    if (v > 255) return 255;
    if (v < 0) return 0;
    return v;
}

static void wallpaper_pixel(int theme, int x, int y, float bx, float by, float px, float py,
                            int br, int bg, int bb, unsigned char *out)
{
    int r = br;
    int g = bg;
    int b = bb;
    float d2 = bx + by;
    if (d2 < 1.0f) {
        float k = 1.0f - d2;
        k = k * k;
        r += (int)(18.0f * k);
        g += (int)(48.0f * k);
        b += (int)(98.0f * k);
    }
    d2 = px + py;
    if (d2 < 1.0f) {
        float k = 1.0f - d2;
        k = k * k;
        r += (int)(62.0f * k);
        g += (int)(24.0f * k);
        b += (int)(94.0f * k);
    }
    if ((x & 47) == 0 && (y & 47) == 0) {
        r += 10;
        g += 12;
        b += 18;
    }
    r = clamp_byte(r);
    g = clamp_byte(g);
    b = clamp_byte(b);
    if (theme == 1) {
        int gv = (r + g + b) / 3;
        r = gv;
        g = gv;
        b = clamp_byte(gv + 8);
    } else if (theme == 2) {
        int tr = b + 40;
        int tg = (g + b) / 2;
        r = clamp_byte(tr);
        g = clamp_byte(tg - 20);
        b = r / 4;
    }
    out[0] = (unsigned char)r;
    out[1] = (unsigned char)g;
    out[2] = (unsigned char)b;
}

static void draw_desktop(Desktop *dt) /* NOSONAR */
{
    RApp *a = &dt->g;
    Canvas *c = &dt->desktop_cv;
    int W = dt->W;
    int H = dt->H;
    int x;
    int y;
    float *blue_x;
    float *purple_x;
    float blue_y;
    float purple_y;
    cv_resize(c, W, H);
    blue_x = (float *)malloc(sizeof(float) * W);
    purple_x = (float *)malloc(sizeof(float) * W);
    if (!blue_x || !purple_x) {
        if (blue_x) free(blue_x);
        if (purple_x) free(purple_x);
        return;
    }
    for (x = 0; x < W; x++) { /* NOSONAR */
        float tx = ((float)x - 0.72f * (float)W) / (0.62f * (float)W);
        float tx2 = ((float)x - 0.20f * (float)W) / (0.55f * (float)W);
        blue_x[x] = tx * tx;
        purple_x[x] = tx2 * tx2;
    }
    for (y = 0; y < H; y++) { /* NOSONAR */
        float t = (float)y / (float)(H - 1);
        int br = (int)(10.0f + (18.0f - 10.0f) * t);
        int bg = (int)(17.0f + (14.0f - 17.0f) * t);
        int bb = (int)(32.0f + (42.0f - 32.0f) * t);
        float dy = ((float)y - 0.30f * (float)H) / (0.62f * (float)W);
        float dy2 = ((float)y - 0.78f * (float)H) / (0.55f * (float)W);
        unsigned char *row = c->rgb + (size_t)y * (size_t)W * 3;
        blue_y = dy * dy;
        purple_y = dy2 * dy2;
        for (x = 0; x < W; x++) { /* NOSONAR */
            wallpaper_pixel(dt->theme, x, y, blue_x[x], blue_y, purple_x[x], purple_y, br, bg, bb, row + x * 3);
        }
    }
    free(blue_x);
    free(purple_x);

    /* desktop icons + labels */
    for (y = 0; y < DESK_NUM_ICONS; y++) { /* NOSONAR */
        int ix = 44;
        int iy = 62 + y * 100;
        int cx = ix + 30;
        cv_round_rect_alpha(c, ix - 8, iy - 8, 76, 86, 14, RD_RGB(15, 23, 42), 70);
        cv_round_rect_border(c, ix - 8, iy - 8, 76, 86, 14, RD_RGB(96, 165, 250), 50, 1);
        cv_draw_icon(c, desk_icon_kind[y], ix, iy, 60);
        rd_text_draw_center(c, a, RD_FONT_UI, cx, iy + 76, desk_icon_label[y], C_TEXT, 255);
    }
    rd_text_draw(c, a, RD_FONT_SMALL, W - 26 - rd_text_width(a, RD_FONT_SMALL, "ReUnix Desktop 1.0 Preview  |  ReUnix Modern  |  AT&T System V R4.2"),
                 H - 22, "ReUnix Desktop 1.0 Preview  |  ReUnix Modern  |  AT&T System V R4.2", C_MUTED, 220);
    rd_present(a, dt->desktop_win, c);
}

void rd_redraw_desktop(Desktop *dt)
{
    draw_desktop(dt);
}

static void create_windows(Desktop *dt)
{
    Display *dpy = dt->g.dpy;
    XSetWindowAttributes swa;
    unsigned long mask;

    memset(&swa, 0, sizeof(swa));
    swa.override_redirect = True;
    swa.background_pixel = bg_pixel(&dt->g);
    swa.event_mask = ExposureMask | ButtonPressMask | PointerMotionMask | LeaveWindowMask;
    mask = CWOverrideRedirect | CWBackPixel | CWEventMask;
    dt->desktop_win = XCreateWindow(dpy, dt->g.root, 0, 0, (unsigned int)dt->W, (unsigned int)dt->H, 0,
                                    CopyFromParent, InputOutput, CopyFromParent, mask, &swa);
    define_pointer(dt, dt->desktop_win);
    XMapWindow(dpy, dt->desktop_win);
    XLowerWindow(dpy, dt->desktop_win);
    cv_init(&dt->desktop_cv, dt->W, dt->H);

    swa.event_mask = ExposureMask | ButtonPressMask | ButtonReleaseMask | PointerMotionMask | LeaveWindowMask;
    dt->panel_win = XCreateWindow(dpy, dt->g.root, 0, 0, (unsigned int)dt->W, RD_PANEL_H, 0,
                                  CopyFromParent, InputOutput, CopyFromParent, mask, &swa);
    define_pointer(dt, dt->panel_win);
    XMapWindow(dpy, dt->panel_win);
    cv_init(&dt->panel_cv, dt->W, RD_PANEL_H);

    dt->dock_w = DOCK_W;
    dt->dock_h = DOCK_H;
    dt->dock_x = (dt->W - DOCK_W) / 2;
    dt->dock_y = dt->H - DOCK_H - 14;
    swa.event_mask = ExposureMask | ButtonPressMask | ButtonReleaseMask | PointerMotionMask | LeaveWindowMask;
    dt->dock_win = XCreateWindow(dpy, dt->g.root, dt->dock_x, dt->dock_y, DOCK_W, DOCK_H, 0,
                                 CopyFromParent, InputOutput, CopyFromParent, mask, &swa);
    define_pointer(dt, dt->dock_win);
    shape_round(dt, dt->dock_win, DOCK_W, DOCK_H, 18);
    XMapWindow(dpy, dt->dock_win);
    cv_init(&dt->dock_cv, DOCK_W, DOCK_H);

    swa.event_mask = ExposureMask | ButtonPressMask | ButtonReleaseMask | PointerMotionMask | LeaveWindowMask;
    dt->menu_win = XCreateWindow(dpy, dt->g.root, 8, RD_PANEL_H + 2, MENU_W, MENU_H, 0,
                                 CopyFromParent, InputOutput, CopyFromParent, mask, &swa);
    define_pointer(dt, dt->menu_win);
    shape_round(dt, dt->menu_win, MENU_W, MENU_H, 14);
    cv_init(&dt->menu_cv, MENU_W, MENU_H);
    XSelectInput(dpy, dt->g.root, SubstructureRedirectMask | SubstructureNotifyMask);
    XSync(dpy, False);
}

typedef struct {
    const char *name;
    int action;
} OpenKey;

static const OpenKey open_keys[] = {
    { "files", RD_ACTION_FILES },
    { "editor", RD_ACTION_EDITOR },
    { "calc", RD_ACTION_CALC },
    { "clock", RD_ACTION_CLOCK },
    { "proc", RD_ACTION_PROC },
    { "term", RD_ACTION_TERM2 },
    { "img", RD_ACTION_IMG },
    { "arch", RD_ACTION_ARCH },
    { "disk", RD_ACTION_DISK },
    { "settings", RD_ACTION_SETTINGS },
    { "pkg", RD_ACTION_PKG },
    { "menued", RD_ACTION_MENUED },
    { "info", RD_ACTION_INFO },
    { "terminal", RD_ACTION_TERM },
    { "vi", RD_ACTION_VI }
};

static void auto_open(Desktop *dt)
{
    const char *env = getenv("REUNIX_DESKTOP_OPEN");
    char buf[256];
    const char *p;
    char *q;
    if (!env || !env[0]) return;
    strncpy(buf, env, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = 0;
    p = buf;
    while (*p) {
        unsigned int i;
        q = strchr(p, ',');
        if (q) *q = 0;
        while (*p == ' ' || *p == 9) p++;
        for (i = 0; i < sizeof(open_keys) / sizeof(open_keys[0]); i++) {
            if (strcmp(p, open_keys[i].name) == 0) {
                rd_launch_app(dt, open_keys[i].action);
                break;
            }
        }
        if (!q) break;
        p = q + 1;
    }
}

static void handle_button_press(Desktop *dt, XButtonEvent *ev) /* NOSONAR */
{
    Display *dpy = dt->g.dpy;
    Window win = ev->window;
    if (win == dt->desktop_win) {
        int i;
        hide_menu(dt);
        for (i = 0; i < DESK_NUM_ICONS; i++) { /* NOSONAR */
            int ix = 44;
            int iy = 62 + i * 100;
            if (ev->x >= ix - 10 && ev->x <= ix + 70 && ev->y >= iy - 10 && ev->y <= iy + 80) {
                rd_launch_app(dt, desk_icon_action[i]);
                break;
            }
        }
        return;
    }
    if (win == dt->panel_win) {
        int wi;
        if (ev->x >= dt->menu_btn_x && ev->x <= dt->menu_btn_x + dt->menu_btn_w &&
            ev->y >= dt->menu_btn_y && ev->y <= dt->menu_btn_y + dt->menu_btn_h) {
            if (dt->menu_open) hide_menu(dt); else show_menu(dt);
            return;
        }
        for (wi = 0; wi < RD_MAX_WORKSPACES; wi++) { /* NOSONAR */
            if (ev->x >= dt->ws_x[wi] && ev->x <= dt->ws_x[wi] + 26 && ev->y >= 7 && ev->y <= 31) {
                switch_workspace(dt, wi);
                return;
            }
        }
        hide_menu(dt);
        {
            int i;
            for (i = 0; i < dt->task_count; i++) { /* NOSONAR */
                if (ev->x >= dt->task_x[i] && ev->x <= dt->task_x[i] + dt->task_w[i] && ev->y >= 6 && ev->y <= 32) {
                    int twi = dt->task_win[i];
                    if (dt->wins[twi].minimized) { /* NOSONAR */
                        dt->wins[twi].minimized = 0;
                        XMapWindow(dpy, dt->wins[twi].frame);
                        focus_win(dt, twi);
                    } else if (dt->focus == twi) {
                        minimize_win(dt, twi);
                    } else {
                        focus_win(dt, twi);
                    }
                    return;
                }
            }
        }
        return;
    }
    if (win == dt->dock_win) {
        int i;
        hide_menu(dt);
        for (i = 0; i < DOCK_NUM_ICONS; i++) { /* NOSONAR */
            int bx = 16 + i * 56;
            if (ev->x >= bx - 4 && ev->x <= bx + 44 && ev->y >= 8 && ev->y <= 56) {
                rd_launch_app(dt, dock_icon_action[i]);
                break;
            }
        }
        return;
    }
    if (win == dt->menu_win) {
        int row = (ev->y - 54) / 52;
        int i = -1;
        if (ev->y >= 54) i = menu_visible_at(dt, row);
        if (i >= 0) {
            hide_menu(dt);
            rd_launch_app(dt, menu_defs[i].action);
        }
        return;
    }
    {
        int idx = find_frame(dt, win);
        if (idx >= 0) {
            Win *w = &dt->wins[idx];
            hide_menu(dt);
            focus_win(dt, idx);
            if (ev->y <= RD_TITLE_H) {
                int cy = RD_TITLE_H / 2;
                int dx_close = ev->x - (w->w - 22);
                int dx_max = ev->x - (w->w - 46);
                int dx_min = ev->x - (w->w - 70);
                if (dx_close * dx_close + (ev->y - cy) * (ev->y - cy) <= 121) {
                    close_win(dt, idx);
                    return;
                }
                if (dx_max * dx_max + (ev->y - cy) * (ev->y - cy) <= 121) {
                    maximize_toggle(dt, idx);
                    return;
                }
                if (dx_min * dx_min + (ev->y - cy) * (ev->y - cy) <= 121) {
                    minimize_win(dt, idx);
                    return;
                }
                dt->drag_mode = 1;
                dt->drag_win = idx;
                dt->drag_dx = ev->x_root - w->x;
                dt->drag_dy = ev->y_root - w->y;
                XGrabPointer(dpy, w->frame, True, ButtonMotionMask | ButtonReleaseMask,
                             GrabModeAsync, GrabModeAsync, None, None, CurrentTime);
            } else if (ev->x >= w->w - 22 && ev->y >= w->h - 22) {
                dt->drag_mode = 2;
                dt->drag_win = idx;
                dt->drag_dx = ev->x_root;
                dt->drag_dy = ev->y_root;
                dt->drag_w = w->cw;
                dt->drag_h = w->ch;
                XGrabPointer(dpy, w->frame, True, ButtonMotionMask | ButtonReleaseMask,
                             GrabModeAsync, GrabModeAsync, None, None, CurrentTime);
            }
            return;
        }
        idx = find_client(dt, win);
        if (idx >= 0) {
            Win *w = &dt->wins[idx];
            hide_menu(dt);
            focus_win(dt, idx);
            if (w->internal && w->app == RD_APP_FILES) app_files_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_CALC) app_calc_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_CLOCK) app_clock_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_PROC) app_proc_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_TERM2) app_term_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_IMG) app_img_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_ARCH) app_arch_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_DISK) app_disk_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_SETTINGS) app_settings_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_PKG) app_pkg_click(dt, idx, ev->x, ev->y, ev->button);
            else if (w->internal && w->app == RD_APP_MENUED) app_menu_ed_click(dt, idx, ev->x, ev->y, ev->button);
        }
    }
}

static void handle_motion(Desktop *dt, XMotionEvent *ev) /* NOSONAR */
{
    if (dt->drag_mode == 1 && dt->drag_win >= 0) {
        Win *w = &dt->wins[dt->drag_win];
        int nx = ev->x_root - dt->drag_dx;
        int ny = ev->y_root - dt->drag_dy;
        if (ny < RD_PANEL_H) ny = RD_PANEL_H;
        if (nx > dt->W - 100) nx = dt->W - 100;
        if (nx < -w->w + 100) nx = -w->w + 100;
        if (ny > dt->H - 60) ny = dt->H - 60;
        w->x = nx; w->y = ny;
        XMoveWindow(dt->g.dpy, w->frame, nx, ny);
        return;
    }
    if (dt->drag_mode == 2 && dt->drag_win >= 0) {
        int nw = dt->drag_w + (ev->x_root - dt->drag_dx);
        int nh = dt->drag_h + (ev->y_root - dt->drag_dy);
        if (nw < 300) nw = 300;
        if (nh < 180) nh = 180;
        if (dt->wins[dt->drag_win].x + nw + 2 * RD_BORDER > dt->W) nw = dt->W - dt->wins[dt->drag_win].x - 2 * RD_BORDER;
        if (dt->wins[dt->drag_win].y + nh + RD_TITLE_H + RD_BORDER > dt->H) nh = dt->H - dt->wins[dt->drag_win].y - RD_TITLE_H - RD_BORDER;
        resize_frame(dt, dt->drag_win, nw, nh);
        return;
    }
    if (ev->window == dt->panel_win) {
        int h = -2;
        int i;
        if (ev->x >= dt->menu_btn_x && ev->x <= dt->menu_btn_x + dt->menu_btn_w &&
            ev->y >= dt->menu_btn_y && ev->y <= dt->menu_btn_y + dt->menu_btn_h) h = -1;
        for (i = 0; i < dt->task_count; i++) /* NOSONAR */
            if (ev->x >= dt->task_x[i] && ev->x <= dt->task_x[i] + dt->task_w[i] && ev->y >= 6 && ev->y <= 32) h = i;
        if (h != dt->panel_hover) { dt->panel_hover = h; rd_draw_panel(dt); }
    } else if (ev->window == dt->dock_win) {
        int h = -1;
        int i;
        for (i = 0; i < DOCK_NUM_ICONS; i++) { /* NOSONAR */
            int bx = 16 + i * 56;
            if (ev->x >= bx - 4 && ev->x <= bx + 44 && ev->y >= 8 && ev->y <= 56) h = i;
        }
        if (h != dt->dock_hover) { dt->dock_hover = h; rd_draw_dock(dt); }
    } else if (ev->window == dt->menu_win) {
        int h = -1;
        if (ev->y >= 54) {
            int i = (ev->y - 54) / 52;
            if (i >= 0 && i < rd_menu_visible_count(dt)) h = i;
        }
        if (h != dt->menu_hover) { dt->menu_hover = h; dt->menu_hover_dirty = 1; }
    }
}

static void handle_configure_request(Desktop *dt, XConfigureRequestEvent *ev)
{
    Display *dpy = dt->g.dpy;
    int idx = find_client(dt, ev->window);
    if (idx >= 0) {
        Win *w = &dt->wins[idx];
        int cw = w->cw;
        int ch = w->ch;
        if (ev->value_mask & CWWidth) cw = ev->width;
        if (ev->value_mask & CWHeight) ch = ev->height;
        if (ev->value_mask & (CWWidth | CWHeight)) resize_frame(dt, idx, cw, ch);
        if (ev->value_mask & CWX || ev->value_mask & CWY) {
            int nx = (ev->value_mask & CWX) ? ev->x : w->x;
            int ny = (ev->value_mask & CWY) ? ev->y : w->y;
            if (ny < RD_PANEL_H) ny = RD_PANEL_H;
            w->x = nx; w->y = ny;
            XMoveWindow(dpy, w->frame, nx, ny);
        }
        if (ev->value_mask & CWStackMode) XRaiseWindow(dpy, w->frame);
        return;
    }
    {
        XWindowChanges wc;
        memset(&wc, 0, sizeof(wc));
        wc.x = ev->x; wc.y = ev->y; wc.width = ev->width; wc.height = ev->height;
        wc.border_width = ev->border_width; wc.sibling = ev->above; wc.stack_mode = ev->detail;
        XConfigureWindow(dpy, ev->window, (unsigned int)ev->value_mask, &wc);
    }
}

static void manage_external(Desktop *dt, Window win)
{
    Display *dpy = dt->g.dpy;
    XWindowAttributes wa;
    int idx;
    Win *w;
    char *name = 0;
    if (find_client(dt, win) >= 0) return;
    if (win == dt->desktop_win || win == dt->panel_win || win == dt->dock_win || win == dt->menu_win) return;
    if (XGetWindowAttributes(dpy, win, &wa) == 0) return;
    if (wa.override_redirect) { XMapWindow(dpy, win); return; }
    idx = win_alloc(dt);
    if (idx < 0) { XMapWindow(dpy, win); return; }
    w = &dt->wins[idx];
    memset(w, 0, sizeof(*w));
    w->used = 1;
    w->internal = 0;
    w->app = RD_APP_EXT;
    w->ws = dt->workspace;
    w->client = win;
    w->cw = wa.width;
    w->ch = wa.height;
    w->x = wa.x;
    w->y = wa.y;
    if (w->x <= 0 && w->y <= 0) {
        w->x = 150 + 30 * (idx % 6);
        w->y = 90 + 30 * (idx % 6);
    }
    if (w->cw < 200) w->cw = 200;
    if (w->ch < 120) w->ch = 120;
    if (XFetchName(dpy, win, &name) && name) {
        strncpy(w->title, name, sizeof(w->title) - 1);
        XFree(name);
    } else {
        strcpy(w->title, "Application");
    }
    XAddToSaveSet(dpy, win);
    setup_frame(dt, idx, w->cw, w->ch, w->x, w->y);
    XSetInputFocus(dpy, win, RevertToPointerRoot, CurrentTime);
    focus_win(dt, idx);
}

static void handle_root_key(Desktop *dt, XKeyEvent *ev)
{
    KeySym ks = XLookupKeysym(ev, 0);
    if ((ev->state & ControlMask) && (ev->state & Mod1Mask)) {
        if (ks == XK_Left) switch_workspace(dt, dt->workspace - 1);
        else if (ks == XK_Right) switch_workspace(dt, dt->workspace + 1);
    } else if ((ev->state & Mod1Mask) && (ks == XK_Tab)) {
        int i;
        int cur = dt->focus < 0 ? 0 : dt->focus;
        for (i = 1; i <= RD_MAX_WINS; i++) { /* NOSONAR */
            int k = (cur + i) % RD_MAX_WINS;
            if (dt->wins[k].used && dt->wins[k].ws == dt->workspace && !dt->wins[k].minimized) {
                focus_win(dt, k);
                break;
            }
        }
    }
}

void rd_notify(Desktop *dt, const char *text)
{
    Display *dpy = dt->g.dpy;
    RApp *a = &dt->g;
    Canvas *c;
    if (!dt) return;
    strncpy(dt->notif_text, text ? text : "", sizeof(dt->notif_text) - 1);
    dt->notif_text[sizeof(dt->notif_text) - 1] = 0;
    if (!dt->notif_win) {
        XSetWindowAttributes swa;
        unsigned long mask;
        memset(&swa, 0, sizeof(swa));
        swa.override_redirect = True;
        swa.background_pixel = bg_pixel(&dt->g);
        mask = CWOverrideRedirect | CWBackPixel;
        dt->notif_win = XCreateWindow(dpy, dt->g.root, dt->W - 380, RD_PANEL_H + 10, 360, 52, 0,
                                      CopyFromParent, InputOutput, CopyFromParent, mask, &swa);
        cv_init(&dt->notif_cv, 360, 52);
    }
    c = &dt->notif_cv;
    cv_round_rect_grad(c, 0, 0, 360, 52, 12, RD_RGB(30, 64, 120), RD_RGB(15, 23, 42));
    cv_round_rect_border(c, 0, 0, 360, 52, 12, rd_accent_color(dt), 255, 1);
    rd_text_draw(c, a, RD_FONT_BOLD, 16, 22, "ReUnix Desktop 1.0 Preview", C_TEXT, 255);
    rd_text_draw(c, a, RD_FONT_SMALL, 16, 40, dt->notif_text, C_MUTED, 255);
    XMapRaised(dpy, dt->notif_win);
    XSync(dpy, False);
    rd_present(a, dt->notif_win, c);
    XFlush(dpy);
    dt->notif_until = rd_now_ms() + 3600;
    dt->notif_active = 1;
}

void rd_screenshot(Desktop *dt)
{
    Display *dpy = dt->g.dpy;
    XImage *img;
    int w = dt->W;
    int h = dt->H;
    int x;
    int y;
    int i;
    char path[256];
    FILE *fp;
    unsigned char rev_r[256];
    unsigned char rev_g[256];
    unsigned char rev_b[256];
    mkdir("/work/reunix/screenshots", 0700);
    for (i = 0; i < 256; i++) {
        rev_r[i] = (unsigned char)i;
        rev_g[i] = (unsigned char)i;
        rev_b[i] = (unsigned char)i;
    }
    for (i = 0; i < dt->g.npal && i < RD_PAL_MAX; i++) { /* NOSONAR */
        unsigned long px = dt->g.pal_pix[i] & 255UL;
        rev_r[px] = dt->g.pal_rgb[i][0];
        rev_g[px] = dt->g.pal_rgb[i][1];
        rev_b[px] = dt->g.pal_rgb[i][2];
    }
    img = XGetImage(dpy, dt->g.root, 0, 0, (unsigned int)w, (unsigned int)h, AllPlanes, ZPixmap);
    if (!img) {
        rd_notify(dt, "screenshot failed: XGetImage returned NULL");
        return;
    }
    snprintf(path, sizeof(path), "/work/reunix/screenshots/shot-%ld.ppm", (long)time(0));
    fp = fopen(path, "wb");
    if (!fp) {
        XDestroyImage(img);
        rd_notify(dt, "screenshot failed: cannot write file");
        return;
    }
    fprintf(fp, "P6\n%d %d\n255\n", w, h);
    for (y = 0; y < h; y++) { /* NOSONAR */
        unsigned char *row = (unsigned char *)img->data + (size_t)y * (size_t)img->bytes_per_line;
        for (x = 0; x < w; x++) { /* NOSONAR */
            unsigned char px = row[x];
            unsigned char rgb[3];
            rgb[0] = rev_r[px];
            rgb[1] = rev_g[px];
            rgb[2] = rev_b[px];
            (void)fwrite(rgb, 1, 3, fp);
        }
    }
    fclose(fp);
    XDestroyImage(img);
    {
        char msg[220];
        snprintf(msg, sizeof(msg), "Screenshot saved: %s", path);
        rd_notify(dt, msg);
    }
}

void rd_settings_save(const Desktop *dt)
{
    FILE *fp = fopen("/work/reunix/desktop.conf", "w");
    if (!fp) return;
    fprintf(fp, "theme %d\naccent %d\n", dt->theme, dt->accent);
    fclose(fp);
}

static void rd_settings_load(Desktop *dt)
{
    FILE *fp = fopen("/work/reunix/desktop.conf", "r");
    char key[32];
    int v;
    int th = 0;
    int ac = 0;
    if (!fp) return;
    while (fscanf(fp, "%31s %d", key, &v) == 2) {
        if (strcmp(key, "theme") == 0 && v >= 0 && v < 3) th = v;
        else if (strcmp(key, "accent") == 0 && v >= 0 && v < 3) ac = v;
    }
    fclose(fp);
    dt->theme = th;
    dt->accent = ac;
}

void rd_menu_save(const Desktop *dt)
{
    FILE *fp = fopen("/work/reunix/menu.conf", "w");
    int i = 0;
    if (!fp) return;
    while (i < RD_NUM_ACTIONS) {
        fprintf(fp, "%d %d\n", i, dt->menu_hidden[i]);
        i++;
    }
    fclose(fp);
}

static void rd_menu_load(Desktop *dt)
{
    FILE *fp = fopen("/work/reunix/menu.conf", "r");
    int i;
    int v;
    if (!fp) return;
    while (fscanf(fp, "%d %d", &i, &v) == 2) {
        if (i >= 0 && i < RD_NUM_ACTIONS) dt->menu_hidden[i] = v ? 1 : 0;
    }
    fclose(fp);
}

static void handle_event(Desktop *dt, XEvent *ev) /* NOSONAR */
{
    Display *dpy = dt->g.dpy;
    switch (ev->type) {
    case Expose:
        if (ev->xexpose.count != 0) break;
        if (ev->xexpose.window == dt->desktop_win) rd_present(&dt->g, dt->desktop_win, &dt->desktop_cv);
        else if (ev->xexpose.window == dt->panel_win) rd_draw_panel(dt);
        else if (ev->xexpose.window == dt->dock_win) rd_draw_dock(dt);
        else if (ev->xexpose.window == dt->menu_win) {
            if (dt->menu_cache_ready && dt->menu_baked_hover == dt->menu_hover) {
                rd_present(&dt->g, dt->menu_win, &dt->menu_cv);
            } else {
                rd_draw_menu(dt);
            }
        }
        else {
            int idx = find_frame(dt, ev->xexpose.window);
            if (idx >= 0) draw_titlebar(dt, idx);
            else {
                idx = find_client(dt, ev->xexpose.window);
                if (idx >= 0 && dt->wins[idx].internal) rd_win_redraw(dt, idx); /* NOSONAR */
            }
        }
        break;
    case MapRequest:
        manage_external(dt, ev->xmaprequest.window);
        break;
    case ConfigureRequest:
        handle_configure_request(dt, &ev->xconfigurerequest);
        break;
    case UnmapNotify: {
        int idx = find_client(dt, ev->xunmap.window);
        if (idx >= 0) {
            Win *w = &dt->wins[idx];
            if (!w->mapping && !w->ignore_unmap && !w->minimized && ev->xunmap.event != w->frame) {
                w->used = 0;
                if (w->frame) XDestroyWindow(dpy, w->frame); /* NOSONAR */
                w->frame = 0;
                cv_free(&w->cv);
                cv_free(&w->title_cv);
                if (dt->focus == idx) { dt->focus = -1; focus_win(dt, -1); } /* NOSONAR */
                rd_draw_panel(dt);
                rd_draw_dock(dt);
            }
        }
        break;
    }
    case DestroyNotify: {
        int idx = find_client(dt, ev->xdestroywindow.window);
        if (idx >= 0) {
            Win *w = &dt->wins[idx];
            w->used = 0;
            if (w->frame) XDestroyWindow(dpy, w->frame);
            w->frame = 0;
            w->client = 0;
            cv_free(&w->cv);
            cv_free(&w->title_cv);
            if (dt->focus == idx) { dt->focus = -1; focus_win(dt, -1); }
            rd_draw_panel(dt);
            rd_draw_dock(dt);
        }
        break;
    }
    case PropertyNotify: {
        int idx = find_client(dt, ev->xproperty.window);
        if (idx >= 0 && ev->xproperty.atom == XA_WM_NAME) {
            Win *w = &dt->wins[idx];
            char *name = 0;
            if (XFetchName(dpy, w->client, &name) && name) {
                strncpy(w->title, name, sizeof(w->title) - 1);
                w->title[sizeof(w->title) - 1] = 0;
                XFree(name);
                draw_titlebar(dt, idx);
                rd_draw_panel(dt);
            }
        }
        break;
    }
    case ButtonPress:
        handle_button_press(dt, &ev->xbutton);
        break;
    case ButtonRelease:
        if (dt->drag_mode) {
            dt->drag_mode = 0;
            dt->drag_win = -1;
            XUngrabPointer(dpy, CurrentTime);
        }
        break;
    case MotionNotify:
        handle_motion(dt, &ev->xmotion);
        break;
    case KeyPress: {
        int idx;
        if (ev->xkey.window == dt->g.root) {
            handle_root_key(dt, &ev->xkey);
            break;
        }
        idx = find_client(dt, ev->xkey.window);
        if (idx >= 0 && dt->wins[idx].internal) {
            int app = dt->wins[idx].app;
            if (app == RD_APP_EDITOR) app_editor_key(dt, idx, &ev->xkey);
            else if (app == RD_APP_CALC) app_calc_key(dt, idx, &ev->xkey);
            else if (app == RD_APP_FILES) app_files_key(dt, idx, &ev->xkey);
            else if (app == RD_APP_PROC) app_proc_key(dt, idx, &ev->xkey);
            else if (app == RD_APP_TERM2) app_term_key(dt, idx, &ev->xkey);
            else if (app == RD_APP_IMG) app_img_key(dt, idx, &ev->xkey);
            else if (app == RD_APP_ARCH) app_arch_key(dt, idx, &ev->xkey);
        }
        break;
    }
    case LeaveNotify:
        if (ev->xcrossing.window == dt->panel_win && dt->panel_hover != -2) { dt->panel_hover = -2; rd_draw_panel(dt); }
        if (ev->xcrossing.window == dt->dock_win && dt->dock_hover != -1) { dt->dock_hover = -1; rd_draw_dock(dt); }
        if (ev->xcrossing.window == dt->menu_win && dt->menu_hover != -1) { dt->menu_hover = -1; dt->menu_hover_dirty = 1; }
        break;
    default:
        break;
    }
}

static void install_key_grabs(Desktop *dt)
{
    RApp *a = &dt->g;
    KeyCode ktab = XKeysymToKeycode(a->dpy, XK_Tab);
    KeyCode kleft = XKeysymToKeycode(a->dpy, XK_Left);
    KeyCode kright = XKeysymToKeycode(a->dpy, XK_Right);
    if (ktab) XGrabKey(a->dpy, ktab, Mod1Mask, a->root, False, GrabModeAsync, GrabModeAsync);
    if (kleft) XGrabKey(a->dpy, kleft, ControlMask | Mod1Mask, a->root, False, GrabModeAsync, GrabModeAsync);
    if (kright) XGrabKey(a->dpy, kright, ControlMask | Mod1Mask, a->root, False, GrabModeAsync, GrabModeAsync);
    XFlush(a->dpy);
}

static void clock_redraw_all(Desktop *dt)
{
    int i;
    for (i = 0; i < RD_MAX_WINS; i++) { /* NOSONAR */
        const Win *w = &dt->wins[i];
        if (w->used && w->internal && w->app == RD_APP_CLOCK && !w->minimized)
            app_clock_draw(dt, i);
    }
}

static void tick_clock(Desktop *dt)
{
    time_t now = time(0);
    struct tm tmv;
    rd_localtime(now, &tmv);
    if (tmv.tm_min != dt->last_clock_min) {
        dt->last_clock_min = tmv.tm_min;
        rd_draw_panel(dt);
    }
    if (tmv.tm_sec != dt->last_clock_sec) {
        dt->last_clock_sec = tmv.tm_sec;
        if (tmv.tm_sec % 5 == 0) clock_redraw_all(dt);
    }
    if (dt->notif_active && rd_now_ms() > dt->notif_until) {
        XUnmapWindow(dt->g.dpy, dt->notif_win);
        dt->notif_active = 0;
    }
}

static void event_loop(Desktop *dt)
{
    RApp *a = &dt->g;
    int xfd = ConnectionNumber(a->dpy);
    for (;;) {
        fd_set fds;
        struct timeval tv;
        FD_ZERO(&fds);
        FD_SET(xfd, &fds);
        tv.tv_sec = 1;
        tv.tv_usec = 0;
        if (select(xfd + 1, &fds, 0, 0, &tv) < 0) break;
        while (XPending(a->dpy)) {
            XEvent ev;
            XNextEvent(a->dpy, &ev);
            handle_event(dt, &ev);
        }
        if (dt->menu_hover_dirty) {
            dt->menu_hover_dirty = 0;
            if (dt->menu_open || dt->menu_baked_hover != -1) rd_draw_menu(dt);
        }
        tick_clock(dt);
        app_term_poll(dt);
    }
}

int main(int argc, char **argv)
{
    Desktop *dt;
    RApp *a;
    (void)argc;
    (void)argv;
    dt = (Desktop *)calloc(1, sizeof(Desktop));
    if (!dt) return 1;
    a = &dt->g;
    if (rd_init(a, 0)) return 1;
    XSetErrorHandler(ignore_xerr);
    fcntl(ConnectionNumber(a->dpy), F_SETFD, FD_CLOEXEC);
    dt->pointer = make_pointer(a->dpy);
    dt->W = a->width;
    dt->H = a->height;
    dt->focus = -1;
    dt->menu_hover = -1;
    dt->panel_hover = -2;
    dt->dock_hover = -1;
    dt->last_clock_min = -1;
    dt->last_clock_sec = -1;
    rd_settings_load(dt);
    rd_menu_load(dt);
    create_windows(dt);
    rd_draw_menu(dt);
    install_key_grabs(dt);
    draw_desktop(dt);
    rd_draw_panel(dt);
    rd_draw_dock(dt);
    auto_open(dt);
    event_loop(dt);
    return 0;
}
