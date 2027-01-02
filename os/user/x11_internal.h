/* ReUnix project code; not part of original Research Unix V7.
 * Internal interfaces of the ReUnix X11 wire-protocol display server. */

#ifndef REUNIX_X11_INTERNAL_H
#define REUNIX_X11_INTERNAL_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "v7_sys.h"
#include "reunix/v7_devices.h"
#include "x11_wire.h"

#define X11_MAX_CLIENTS 16
#define X11_MAX_WINDOWS 128
#define X11_MAX_PIXMAPS 48
#define X11_MAX_GCS 96
#define X11_MAX_PROPS 64
#define X11_MAX_ATOMS 512
#define X11_MAX_SHAPE_RECTS 24
#define X11_MAX_SELECTIONS 16

#define X11_FRAME_BORDER 3
#define X11_TITLE_H 22
#define X11_BTN_SIZE 16
#define X11_PANEL_H 28

extern int x11_external_wm;
void x11_update_external_wm(void);
#define X11_WORKSPACES 4

struct x11_point {
    int32_t px;
    int32_t py;
    int ex;
    int ey;
};

struct x11_win_create {
    int client;
    uint32_t id;
    uint32_t parent;
    int16_t x;
    int16_t y;
    uint16_t w;
    uint16_t h;
    uint16_t bw;
    uint8_t depth;
    uint16_t wclass;
    uint32_t visual;
    uint32_t mask;
    const uint8_t *values;
};

struct x11_surface {
    uint32_t *pixels;
    uint32_t w;
    uint32_t h;
};

static inline struct x11_surface x11_surface_make(uint32_t *pixels,
                                                  uint32_t w, uint32_t h)
{
    struct x11_surface s;
    s.pixels = pixels;
    s.w = w;
    s.h = h;
    return s;
}

struct x11_rect {
    int16_t x;
    int16_t y;
    uint16_t w;
    uint16_t h;
};

struct x11_prop {
    int used;
    uint32_t atom;
    uint32_t type;
    uint8_t format;
    uint32_t nbytes;
    uint8_t *data;
};

struct x11_window {
    int used;
    uint32_t id;
    int client;              /* -1 for server-owned windows */
    uint32_t parent;
    int is_root;
    int is_frame;
    uint32_t client_win;     /* frame -> content window id */
    uint32_t frame_id;       /* content window -> frame id (0 unmanaged) */
    int16_t x;/* relative to parent */
    int16_t y;/* relative to parent */
    uint16_t w;
    uint16_t h;
    uint16_t bw;
    uint8_t depth;
    uint8_t class;
    int mapped;
    int map_pending;
    int override_redirect;
    int has_bg;
    uint32_t bg_pixel;
    uint32_t border_pixel;
    uint32_t event_mask;
    uint32_t all_event_mask;
    uint32_t client_masks[X11_MAX_CLIENTS];
    uint32_t do_not_propagate;
    uint32_t colormap;
    uint32_t *pixels;
    int pixels_mmapped;
    struct x11_prop props[X11_MAX_PROPS];
    struct x11_rect shape_bounding[X11_MAX_SHAPE_RECTS];
    int n_shape_bounding;
    struct x11_rect shape_clip[X11_MAX_SHAPE_RECTS];
    int n_shape_clip;
    struct x11_rect shape_input[X11_MAX_SHAPE_RECTS];
    int n_shape_input;
    int z;
    int workspace;
    int minimized;
    int maximized;
    int fullscreen;
    int16_t save_x;
    int16_t save_y;
    uint16_t save_w;
    uint16_t save_h;
};

struct x11_pixmap {
    int used;
    uint32_t id;
    int client;
    uint16_t w;
    uint16_t h;
    uint8_t depth;
    uint32_t *pixels;
    int pixels_mmapped;
};

struct x11_gc {
    int used;
    uint32_t id;
    int client;
    uint32_t foreground;
    uint32_t background;
    uint32_t plane_mask;
    uint32_t function;
    uint32_t font;
    int line_width;
};

struct x11_client {
    int used;
    int fd;
    uint32_t seq;
    uint8_t *inbuf;
    uint32_t inlen;
    uint32_t incap;
    int setup_done;
    uint32_t resource_base;
    uint32_t resource_mask;
    uint8_t *outbuf;
    uint32_t outlen;
    uint32_t outcap;
    int out_overflow;
};

struct x11_selection {
    int used;
    uint32_t selection;
    uint32_t owner;
    int owner_client;
};

extern struct x11_client x11_clients[X11_MAX_CLIENTS];
extern struct x11_window x11_windows[X11_MAX_WINDOWS];
extern struct x11_pixmap x11_pixmaps[X11_MAX_PIXMAPS];
extern struct x11_gc x11_gcs[X11_MAX_GCS];
extern struct x11_selection x11_selections[X11_MAX_SELECTIONS];

extern uint32_t x11_screen_width;
extern uint32_t x11_screen_height;
extern int32_t x11_pointer_x;
extern int32_t x11_pointer_y;
extern uint32_t x11_buttons;
extern uint16_t x11_mod_state;
extern uint32_t x11_focus_window;
extern int x11_current_workspace;
extern uint32_t x11_time_now;
extern int x11_fb_fd;
extern int x11_mouse_fd;
extern int x11_kbd_fd;

/* draw.c */
int x11_fb_init(void);
void x11_fb_shutdown(void);
int x11_fb_set_mode(uint32_t width, uint32_t height);
uint32_t *x11_alloc_pixels(uint32_t w, uint32_t h, int *mmapped);
void x11_free_pixels(uint32_t *pixels, uint32_t w, uint32_t h, int mmapped);
struct x11_window *x11_window_at(uint32_t id);
struct x11_pixmap *x11_pixmap_at(uint32_t id);
struct x11_gc *x11_gc_at(uint32_t id);
uint32_t *x11_drawable_pixels(uint32_t id, uint32_t *w, uint32_t *h, uint8_t *depth);
int x11_shape_contains(const struct x11_window *w, const struct x11_rect *rects, int nrects, int x, int y);
void x11_fill_rect_px(struct x11_surface s, int x, int y,
                      int width, int height, uint32_t color);
void x11_text_px(struct x11_surface s, int x, int y,
                 const char *text, uint32_t len, uint32_t color);
void x11_line_px(struct x11_surface s, int x0, int y0,
                 int x1, int y1, uint32_t color);
extern int x11_dirty;
void x11_mark_dirty(void);
void x11_render_all(void);
void x11_panel_click(int x, int y);
int x11_server_panel_shown(void);
int x11_dock_window_mapped(void);
void x11_wm_note_window_type(uint32_t win_id);
void x11_wm_net_wm_state(uint32_t win_id, uint32_t action,
                         uint32_t a0, uint32_t a1);
int x11_fullscreen_window_mapped(void);
void x11_mark_window_exposed(struct x11_window *w);

/* wm.c */
uint32_t x11_now_sec(void);
void x11_emit_event(uint32_t win_id, const uint8_t ev[32], uint32_t mask);
void x11_emit_event_except(uint32_t win_id, const uint8_t ev[32], uint32_t mask,
                           int except_client);
int x11_other_client_mask(const struct x11_window *w, uint32_t mask, int requester);
void x11_send_event_to_client(int client, const uint8_t ev[32]);
void x11_client_write(int client, const uint8_t *data, uint32_t len);
void x11_send_error(int client, uint8_t code, uint16_t seq, uint32_t bad_value,
                    uint8_t major, uint16_t minor);
struct x11_window *x11_create_window(const struct x11_win_create *cr);
int x11_configure_window(struct x11_window *w, uint32_t mask, const uint8_t *values);
int x11_configure_request_redirect(struct x11_window *w, int requester,
                                   uint32_t mask, const uint8_t *values);
int x11_apply_window_attrs(struct x11_window *w, int client, uint32_t mask,
                           const uint8_t *values);
void x11_send_configure_notify(struct x11_window *w);
void x11_map_window(struct x11_window *w, int requester);
void x11_reparent_window(struct x11_window *w, uint32_t new_parent,
                         int16_t x, int16_t y, int requester);
void x11_unmap_window(struct x11_window *w);
void x11_destroy_window(uint32_t id, int notify);
void x11_destroy_client_resources(int client);
void x11_focus_set(uint32_t win_id, int notify);
void x11_raise_window(struct x11_window *w);
void x11_switch_workspace(int ws);
void x11_close_managed_window(struct x11_window *frame);
void x11_send_configure_notify(struct x11_window *w);
void x11_send_map_notify(struct x11_window *w, int synthetic);
int x11_window_abs_xy(const struct x11_window *w, int *ax, int *ay);
int x11_client_area_origin(struct x11_window *w, int *ox, int *oy);
void x11_input_poll(void);
void x11_inject_key(const struct reunix_kbd_event *kev);
void x11_inject_mouse(const struct reunix_mouse_event *mev);
void x11_grab_key(int client, uint32_t window, uint8_t keycode, uint16_t modifiers);
void x11_ungrab_key(int client, uint32_t window, uint8_t keycode, uint16_t modifiers);
void x11_ungrab_client_keys(int client);
int x11_current_ws_visible(const struct x11_window *frame);
int x11_root_children_count(void);

/* server.c */
void x11_send_reply(int client, const uint8_t *buf, uint32_t len);
void x11_send_reply_raw(int client, const uint8_t *buf);
uint32_t x11_atom_intern(const char *name, int only_if_exists);
const char *x11_atom_name(uint32_t atom);
struct x11_prop_set {
    uint32_t win_id;
    uint32_t atom;
    uint32_t type;
    uint8_t format;
    uint32_t nbytes;
    const uint8_t *data;
    int mode;
    int notify;
};

int x11_set_property(const struct x11_prop_set *ps);
struct x11_prop *x11_find_prop(uint32_t win_id, uint32_t atom);
int x11_delete_property(uint32_t win_id, uint32_t atom, int notify);
uint32_t x11_window_title(const struct x11_window *w, char *buf, uint32_t cap);
void x11_selection_set_owner(uint32_t selection, uint32_t owner);
uint32_t x11_selection_owner(uint32_t selection);
void x11_selection_convert(uint32_t requestor, uint32_t selection, uint32_t target,
                           uint32_t property, uint32_t time);
void x11_drop_client(int client);
int x11_server_main(void);

#endif
