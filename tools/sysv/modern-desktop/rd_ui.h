/* ReUnix project code; not part of original Research Unix V7 or AT&T System V sources. */
#ifndef RD_UI_H
#define RD_UI_H

#include "rd.h"

#define RD_PANEL_H 38
#define RD_TITLE_H 34
#define RD_BORDER 5
#define RD_MAX_WINS 24
#define RD_MAX_FILES 96
#define RD_MAX_WORKSPACES 4

#define RD_ACTION_FILES 1
#define RD_ACTION_EDITOR 2
#define RD_ACTION_INFO 3
#define RD_ACTION_TERM 4
#define RD_ACTION_VI 5
#define RD_ACTION_ED 6
#define RD_ACTION_CALC 7
#define RD_ACTION_CLOCK 8
#define RD_ACTION_PROC 9
#define RD_ACTION_TERM2 10
#define RD_ACTION_IMG 11
#define RD_ACTION_ARCH 12
#define RD_ACTION_DISK 13
#define RD_ACTION_SETTINGS 14
#define RD_ACTION_PKG 15
#define RD_ACTION_MENUED 16
#define RD_ACTION_SHOT 17
#define RD_NUM_ACTIONS 17

#define RD_APP_NONE 0
#define RD_APP_FILES 1
#define RD_APP_EDITOR 2
#define RD_APP_INFO 3
#define RD_APP_CALC 4
#define RD_APP_CLOCK 5
#define RD_APP_PROC 6
#define RD_APP_TERM2 7
#define RD_APP_IMG 8
#define RD_APP_ARCH 9
#define RD_APP_DISK 10
#define RD_APP_SETTINGS 11
#define RD_APP_PKG 12
#define RD_APP_MENUED 13
#define RD_APP_EXT 20

#define RD_MAX_PROCS 64
#define RD_PROC_LINE 112
#define RD_MAX_LINES 32
#define RD_MAX_IMG 32

#define C_BG_DARK RD_RGB(10, 15, 24)
#define C_PANEL_TOP RD_RGB(19, 26, 39)
#define C_PANEL_BOT RD_RGB(13, 18, 28)
#define C_SURFACE RD_RGB(20, 27, 40)
#define C_SURFACE2 RD_RGB(28, 37, 54)
#define C_SURFACE3 RD_RGB(38, 50, 70)
#define C_BORDER RD_RGB(43, 55, 74)
#define C_TEXT RD_RGB(238, 243, 250)
#define C_MUTED RD_RGB(148, 163, 184)
#define C_DIM RD_RGB(100, 116, 139)
#define C_ACCENT RD_RGB(96, 165, 250)
#define C_ACCENT2 RD_RGB(59, 130, 246)
#define C_GREEN RD_RGB(46, 194, 126)
#define C_RED RD_RGB(255, 95, 87)
#define C_YELLOW RD_RGB(254, 188, 46)

typedef struct {
    char name[128];
    int isdir;
    long size;
    long mtime;
} RD_DirEnt;

typedef struct { /* NOSONAR */
    int used;
    int internal;
    int app;
    int ws;
    Window frame;
    Window client;
    int x;
    int y;
    int w;
    int h;
    int cw;
    int ch;
    int maximized;
    int minimized;
    int rx;
    int ry;
    int rw;
    int rh;
    int ignore_unmap;
    int mapping;
    char title[192];
    Canvas title_cv;
    Canvas cv;
    /* files app */
    char cwd[512];
    int sel;
    int last_sel;
    long last_click_ms;
    int scroll;
    int fprompt;
    char fbuf[128];
    char fsearch[64];
    /* editor app */
    char ebuf[16384];
    int elen;
    int ecursor;
    int escroll;
    int edirty;
    char epath[512];
    char status[192];
    int eprompt;
    char ebuf2[128];
    int ematch;
    /* calculator app */
    char calc_disp[24];
    int calc_op;
    int calc_enter;
    int calc_err;
    double calc_acc;
    /* clock & calendar app */
    int clock_month;
    /* system monitor app */
    char procs[RD_MAX_PROCS][RD_PROC_LINE];
    int nprocs;
    int proc_scroll;
    long proc_tick;
    int proc_sel;
    long prev_cpu[5];
    long prev_valid;
    int cpu_user;
    int cpu_kern;
    int cpu_idle;
    long memfree_kb;
    long swapfree_kb;
    /* terminal app */
    int tfd;
    int tpid;
    int tesc;
    int tscroll;
    int trow;
    int tcol;
    int trows;
    int tcols;
    int tlen[64];
    char tlines[64][128];
    int tdirty;
    /* image viewer */
    char img_path[256];
    int img_idx;
    int img_count;
    char img_names[RD_MAX_IMG][64];
    int img_w;
    int img_h;
    unsigned char *img_rgb;
    /* disk usage */
    char disk_lines[RD_MAX_LINES][RD_PROC_LINE];
    int disk_n;
    int disk_scroll;
    /* archive manager */
    char arch_path[256];
    char arch_lines[RD_MAX_LINES][RD_PROC_LINE];
    int arch_n;
    int arch_scroll;
    char arch_state[160];
    /* package manager */
    int pkg_sel;
    int pkg_scroll;
    char pkg_lines[RD_MAX_LINES][RD_PROC_LINE];
    int pkg_n;
    char pkg_state[160];
    /* menu editor */
    int me_sel;
} Win;

typedef struct { /* NOSONAR */
    RApp g;
    int W;
    int H;
    Window desktop_win;
    Window panel_win;
    Window dock_win;
    Window menu_win;
    Canvas desktop_cv;
    Canvas panel_cv;
    Canvas dock_cv;
    Canvas menu_cv;
    Win wins[RD_MAX_WINS];
    int focus;
    int menu_open;
    int menu_hover;
    int menu_hover_dirty;
    int menu_cache_ready;
    int menu_baked_hover;
    int menu_btn_x;
    int menu_btn_y;
    int menu_btn_w;
    int menu_btn_h;
    int panel_hover;
    int task_count;
    int task_x[RD_MAX_WINS];
    int task_w[RD_MAX_WINS];
    int task_win[RD_MAX_WINS];
    int dock_hover;
    int dock_x;
    int dock_y;
    int dock_w;
    int dock_h;
    int drag_mode;
    int drag_win;
    int drag_dx;
    int drag_dy;
    int drag_w;
    int drag_h;
    int clicked_win;
    int last_clock_min;
    int last_clock_sec;
    Cursor pointer;
    /* workspaces */
    int workspace;
    int ws_x[RD_MAX_WORKSPACES];
    /* menu editor persistence */
    int menu_hidden[RD_NUM_ACTIONS];
    /* settings */
    int theme;
    int accent;
    /* file clipboard */
    char clip_path[512];
    char clip_name[128];
    /* archive handoff */
    char arch_req[512];
    /* notifications */
    Window notif_win;
    Canvas notif_cv;
    char notif_text[192];
    long notif_until;
    int notif_active;
} Desktop;

/* rd_apps.c */
void app_files_init(Win *w);
void app_files_draw(Desktop *dt, int idx);
void app_files_click(Desktop *dt, int idx, int x, int y, int button);
void app_files_key(Desktop *dt, int idx, XKeyEvent *ev);
void app_editor_init(Win *w);
void app_editor_draw(Desktop *dt, int idx);
void app_editor_key(Desktop *dt, int idx, XKeyEvent *ev);
void app_info_draw(Desktop *dt, int idx);

/* rd_suite.c - calculator, clock & calendar, system monitor */
void app_calc_init(Win *w);
void app_calc_draw(Desktop *dt, int idx);
void app_calc_click(Desktop *dt, int idx, int x, int y, int button);
void app_calc_key(Desktop *dt, int idx, XKeyEvent *ev);
void app_clock_init(Win *w);
void app_clock_draw(Desktop *dt, int idx);
void app_clock_click(Desktop *dt, int idx, int x, int y, int button);
void app_proc_init(Win *w);
void app_proc_draw(Desktop *dt, int idx);
void app_proc_click(Desktop *dt, int idx, int x, int y, int button);
void app_proc_key(Desktop *dt, int idx, XKeyEvent *ev);

/* rd_suite2.c - terminal, image viewer, disk usage, archive, settings, packages, menu editor */
void app_term_init(Win *w);
void app_term_draw(Desktop *dt, int idx);
void app_term_click(Desktop *dt, int idx, int x, int y, int button);
void app_term_key(Desktop *dt, int idx, XKeyEvent *ev);
void app_term_poll(Desktop *dt);
void app_term_close(Win *w);
void app_img_init(Win *w);
void app_img_draw(Desktop *dt, int idx);
void app_img_click(Desktop *dt, int idx, int x, int y, int button);
void app_img_key(Desktop *dt, int idx, XKeyEvent *ev);
void app_disk_init(Win *w);
void app_disk_draw(Desktop *dt, int idx);
void app_disk_click(Desktop *dt, int idx, int x, int y, int button);
void app_arch_init(Win *w);
void app_arch_draw(Desktop *dt, int idx);
void app_arch_click(Desktop *dt, int idx, int x, int y, int button);
void app_arch_key(Desktop *dt, int idx, XKeyEvent *ev);
void app_arch_refresh(Desktop *dt, int idx);
void app_settings_init(Win *w);
void app_settings_draw(Desktop *dt, int idx);
void app_settings_click(Desktop *dt, int idx, int x, int y, int button);
void app_pkg_init(Win *w);
void app_pkg_draw(Desktop *dt, int idx);
void app_pkg_click(Desktop *dt, int idx, int x, int y, int button);
void app_menu_ed_init(Win *w);
void app_menu_ed_draw(Desktop *dt, int idx);
void app_menu_ed_click(Desktop *dt, int idx, int x, int y, int button);

/* rd_desktop.c */
long rd_now_ms(void);
void rd_format_size(long sz, char *out, int outsz);
int rd_launch_app(Desktop *dt, int action);
void rd_win_redraw(Desktop *dt, int idx);
void rd_draw_titlebar(Desktop *dt, int idx);
void rd_draw_panel(Desktop *dt);
void rd_draw_dock(Desktop *dt);
void rd_draw_menu(Desktop *dt);
void rd_raise_overlays(Desktop *dt);
void rd_notify(Desktop *dt, const char *text);
void rd_screenshot(Desktop *dt);
void rd_settings_save(const Desktop *dt);
void rd_menu_save(const Desktop *dt);
rd_color rd_accent_color(const Desktop *dt);
rd_color rd_accent2_color(const Desktop *dt);
void rd_redraw_desktop(Desktop *dt);
int rd_menu_icon(int i);
const char *rd_menu_title(int i);
const char *rd_menu_badge(int i);
int rd_menu_visible_count(const Desktop *dt);

#endif
