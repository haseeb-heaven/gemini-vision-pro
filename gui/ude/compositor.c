/* ReUnix project code; not part of original AT&T Bell Labs Unix V7. */

#include "ude/ude_compositor.h"

#include <string.h>

#include "ude/ude_font.h"
#include "ude/ude_icons.h"
#include "ude/ude_style.h"

static ude_color ude_compositor_title_button_fill(ude_wm_hit_region region)
{
    switch (region) {
    case UDE_WM_HIT_CLOSE_BUTTON:
        return (ude_color){214, 96, 74};
    case UDE_WM_HIT_MAXIMIZE_BUTTON:
        return (ude_color){126, 186, 106};
    case UDE_WM_HIT_MINIMIZE_BUTTON:
        return (ude_color){226, 172, 74};
    default:
        return (ude_color){0, 0, 0};
    }
}

static ude_color ude_compositor_darken(ude_color color, int amount)
{
    int red = (int)color.red - amount;
    int green = (int)color.green - amount;
    int blue = (int)color.blue - amount;

    if (red < 0) {
        red = 0;
    }
    if (green < 0) {
        green = 0;
    }
    if (blue < 0) {
        blue = 0;
    }
    return (ude_color){(uint8_t)red, (uint8_t)green, (uint8_t)blue};
}

static void ude_compositor_draw_window_shadow(ude_framebuffer *framebuffer, ude_window *window)
{
    static const uint8_t alphas[5] = {18U, 30U, 44U, 60U, 78U};

    for (int layer = 4; layer >= 0; layer--) {
        int spread = layer + 1;
        ude_rect shadow = ude_rect_make(window->frame.x - spread,
                                        window->frame.y - spread + 3,
                                        window->frame.width + spread * 2,
                                        window->frame.height + spread * 2);
        ude_fb_blend_rect(framebuffer, shadow, (ude_color){0, 0, 0}, alphas[layer]);
    }
}

static void ude_compositor_draw_dot(ude_framebuffer *framebuffer, ude_rect area,
                                    ude_color color)
{
    int center_x = area.x + area.width / 2;
    int center_y = area.y + area.height / 2;

    ude_fb_fill_rect(framebuffer, ude_rect_make(center_x - 1, center_y - 3, 3, 7), color);
    ude_fb_fill_rect(framebuffer, ude_rect_make(center_x - 3, center_y - 1, 7, 3), color);
    ude_fb_fill_rect(framebuffer, ude_rect_make(center_x - 2, center_y - 2, 5, 5), color);
}

static int ude_compositor_isqrt(int value)
{
    int result = 0;

    while (result * result <= value)
        result++;
    return result > 0 ? result - 1 : 0;
}

static void ude_compositor_draw_circle(ude_framebuffer *framebuffer, int center_x, int center_y,
                                       int radius, ude_color color)
{
    for (int dy = -radius; dy <= radius; dy++) {
        int span = ude_compositor_isqrt(radius * radius - dy * dy);

        ude_fb_fill_rect(framebuffer, ude_rect_make(center_x - span, center_y + dy, span * 2 + 1, 1),
                         color);
    }
}

/* Breeze-style round title bar buttons: 0 = close (X), 1 = minimise (-), 2 = maximise (square). */
static void ude_compositor_draw_breeze_button(ude_framebuffer *framebuffer, ude_rect area,
                                              ude_color background, ude_color glyph, int kind)
{
    int size = area.width < area.height ? area.width : area.height;
    int radius = size / 2;
    int half;
    int center_x = area.x + area.width / 2;
    int center_y = area.y + area.height / 2;

    if (radius < 3)
        radius = 3;
    ude_compositor_draw_circle(framebuffer, center_x, center_y, radius, background);
    half = radius / 2;
    if (kind == 0) {
        for (int offset = -half; offset <= half; offset++) {
            ude_fb_put_pixel(framebuffer, center_x + offset, center_y + offset, glyph);
            ude_fb_put_pixel(framebuffer, center_x + offset, center_y - offset, glyph);
        }
    } else if (kind == 1) {
        ude_fb_fill_rect(framebuffer, ude_rect_make(center_x - half, center_y, half * 2 + 1, 1),
                         glyph);
    } else {
        ude_rect box = ude_rect_make(center_x - half, center_y - half, half * 2 + 1,
                                     half * 2 + 1);
        ude_fb_draw_outline(framebuffer, box, 1, glyph);
    }
}

#define UDE_COMPOSITOR_MAX_RADIUS 8

typedef struct ude_compositor_corner_backup {
    int radius;
    int origin_x[4];
    int origin_y[4];
    ude_color pixels[4][UDE_COMPOSITOR_MAX_RADIUS][UDE_COMPOSITOR_MAX_RADIUS];
} ude_compositor_corner_backup;

static void ude_compositor_capture_corners(ude_framebuffer *framebuffer, ude_rect frame,
                                           int radius, ude_compositor_corner_backup *backup)
{
    memset(backup, 0, sizeof(*backup));
    if (radius <= 0)
        return;
    if (radius > UDE_COMPOSITOR_MAX_RADIUS)
        radius = UDE_COMPOSITOR_MAX_RADIUS;
    backup->radius = radius;
    backup->origin_x[0] = frame.x;
    backup->origin_y[0] = frame.y;
    backup->origin_x[1] = frame.x + frame.width - radius;
    backup->origin_y[1] = frame.y;
    backup->origin_x[2] = frame.x;
    backup->origin_y[2] = frame.y + frame.height - radius;
    backup->origin_x[3] = frame.x + frame.width - radius;
    backup->origin_y[3] = frame.y + frame.height - radius;
    for (int corner = 0; corner < 4; corner++) {
        for (int row = 0; row < radius; row++) {
            for (int col = 0; col < radius; col++) {
                ude_color color = {0, 0, 0};

                (void)ude_fb_get_pixel(framebuffer, backup->origin_x[corner] + col,
                                       backup->origin_y[corner] + row, &color);
                backup->pixels[corner][row][col] = color;
            }
        }
    }
}

static void ude_compositor_restore_rounded_corners(ude_framebuffer *framebuffer,
                                                   const ude_compositor_corner_backup *backup)
{
    int radius = backup->radius;
    int limit = 4 * radius * radius;

    if (radius <= 0)
        return;
    for (int corner = 0; corner < 4; corner++) {
        for (int row = 0; row < radius; row++) {
            for (int col = 0; col < radius; col++) {
                int xd = (corner == 1 || corner == 3) ? radius - 1 - col : col;
                int yd = (corner >= 2) ? radius - 1 - row : row;
                int dx = 2 * xd + 1 - 2 * radius;
                int dy = 2 * yd + 1 - 2 * radius;

                if (dx * dx + dy * dy > limit)
                    ude_fb_put_pixel(framebuffer, backup->origin_x[corner] + col,
                                     backup->origin_y[corner] + row,
                                     backup->pixels[corner][row][col]);
            }
        }
    }
}

static void ude_compositor_draw_resize_corner(ude_framebuffer *framebuffer, ude_window *window,
                                              ude_color color)
{
    ude_rect frame = window->frame;
    int size = 12;

    if (window->state != UDE_WINDOW_STATE_NORMAL || !window->resizable)
        return;

    for (int offset = 0; offset < size; offset += 3) {
        for (int thickness = 0; thickness < 2; thickness++) {
            ude_fb_put_pixel(framebuffer, frame.x + frame.width - 2 - offset,
                             frame.y + frame.height - 2 - thickness, color);
            ude_fb_put_pixel(framebuffer, frame.x + frame.width - 2 - thickness,
                             frame.y + frame.height - 2 - offset, color);
        }
    }
}

void ude_compositor_init(ude_compositor *compositor, ude_framebuffer *framebuffer,
                         ude_window_manager *windows, const ude_theme *theme)
{
    if (compositor == NULL)
        return;

    memset(compositor, 0, sizeof(*compositor));
    compositor->framebuffer = framebuffer;
    compositor->windows = windows;
    compositor->theme = theme != NULL ? theme : ude_theme_dark();
    compositor->full_redraw = true;
}

void ude_compositor_set_background(ude_compositor *compositor,
                                   ude_compositor_background_function draw_background,
                                   void *context)
{
    if (compositor == NULL)
        return;

    compositor->draw_background = draw_background;
    compositor->background_context = context;
}

void ude_compositor_set_overlay(ude_compositor *compositor,
                                ude_compositor_overlay_function draw_overlay, void *context)
{
    if (compositor == NULL)
        return;

    compositor->draw_overlay = draw_overlay;
    compositor->overlay_context = context;
}

void ude_compositor_invalidate_all(ude_compositor *compositor)
{
    if (compositor == NULL)
        return;

    compositor->full_redraw = true;
    compositor->damage_count = 0;
}

void ude_compositor_set_clip(ude_compositor *compositor, ude_rect clip)
{
    if (compositor == NULL)
        return;
    if (ude_rect_is_empty(clip)) {
        compositor->has_clip = false;
        return;
    }
    compositor->clip = clip;
    compositor->has_clip = true;
}

void ude_compositor_mark_damage(ude_compositor *compositor, ude_rect rectangle)
{
    ude_rect screen_area;

    if (compositor == NULL || compositor->framebuffer == NULL || ude_rect_is_empty(rectangle))
        return;

    if (compositor->full_redraw)
        return;

    screen_area = ude_rect_make(0, 0, compositor->framebuffer->width,
                                compositor->framebuffer->height);
    rectangle = ude_rect_intersection(rectangle, screen_area);
    if (ude_rect_is_empty(rectangle))
        return;

    if (compositor->damage_count >= UDE_MAX_DAMAGE_REGIONS) {
        compositor->full_redraw = true;
        compositor->damage_count = 0;
        return;
    }

    compositor->damage_regions[compositor->damage_count++] = rectangle;
}

int ude_compositor_damage_count(const ude_compositor *compositor)
{
    return compositor != NULL ? compositor->damage_count : 0;
}

void ude_compositor_draw_window_frame(ude_compositor *compositor, ude_window *window)
{
    ude_framebuffer *framebuffer;
    ude_color title_color;
    ude_color title_text_color;
    ude_rect title_area;
    ude_rect content_area;
    ude_rect close_area;
    ude_rect minimize_area;
    ude_rect maximize_area;
    ude_compositor_corner_backup corner_backup;
    int title_scale = 1;

    if (compositor == NULL || compositor->framebuffer == NULL || window == NULL ||
        !window->in_use)
        return;

    if (compositor->has_clip) {
        ude_rect outer = ude_rect_make(window->frame.x - 6, window->frame.y - 6,
                                       window->frame.width + 12, window->frame.height + 12);
        if (!ude_rects_intersect(outer, compositor->clip))
            return;
    }

    bool is_active = (window == ude_wm_active_window(compositor->windows));

    framebuffer = compositor->framebuffer;
    title_color = is_active
                      ? compositor->theme->title_background
                      : compositor->theme->title_background_inactive;
    {
        int luminance = (title_color.red * 299 + title_color.green * 587 +
                         title_color.blue * 114) /
                        1000;
        title_text_color = luminance > 150 ? compositor->theme->text
                                           : compositor->theme->title_text;
    }

    ude_compositor_capture_corners(framebuffer, window->frame, compositor->theme->corner_radius,
                                   &corner_backup);
    ude_compositor_draw_window_shadow(framebuffer, window);

    ude_fb_fill_rect(framebuffer,
                     ude_rect_make(window->frame.x + window->frame.width,
                                   window->frame.y + 3, 3, window->frame.height),
                     (ude_color){6, 10, 18});
    ude_fb_fill_rect(framebuffer,
                     ude_rect_make(window->frame.x + 3,
                                   window->frame.y + window->frame.height,
                                   window->frame.width, 3),
                     (ude_color){6, 10, 18});
    ude_fb_fill_rect(framebuffer, window->frame,
                     is_active ? compositor->theme->window_border
                               : compositor->theme->window_border_inactive);
    title_area = ude_wm_window_title_area(window);
    ude_fb_fill_rect(framebuffer, title_area, title_color);
    if (title_area.height > 8) {
        ude_rect sheen = ude_rect_make(title_area.x, title_area.y + title_area.height - 6,
                                      title_area.width, 6);
        ude_fb_fill_gradient(framebuffer, sheen, title_color,
                             ude_compositor_darken(title_color, 14));
    }
    {
        ude_icon_kind icon;
        switch (window->kind) {
        case UDE_WINDOW_KIND_TERMINAL:
            icon = UDE_ICON_TERMINAL;
            break;
        case UDE_WINDOW_KIND_FILE_MANAGER:
            icon = UDE_ICON_FILES;
            break;
        case UDE_WINDOW_KIND_SETTINGS:
            icon = UDE_ICON_SETTINGS;
            break;
        case UDE_WINDOW_KIND_SYSTEM_INFORMATION:
            icon = UDE_ICON_MONITOR;
            break;
        case UDE_WINDOW_KIND_EDITOR:
            icon = UDE_ICON_EDITOR;
            break;
        case UDE_WINDOW_KIND_DEVICES:
            icon = UDE_ICON_CLIPBOARD;
            break;
        default:
            icon = UDE_ICON_APPS;
            break;
        }
        ude_icon_draw(framebuffer, icon,
                      ude_rect_make(title_area.x + 6,
                                    title_area.y + (title_area.height - 12) / 2, 12, 12),
                      title_text_color, compositor->theme->accent);
    }
    if (is_active) {
        ude_fb_fill_rect(framebuffer,
                         ude_rect_make(title_area.x, title_area.y + title_area.height - 1,
                                       title_area.width, 1),
                         compositor->theme->accent);
    }

    close_area = ude_wm_close_button_area(window);
    maximize_area = ude_wm_maximize_button_area(window);
    minimize_area = ude_wm_minimize_button_area(window);

    if (compositor->theme->corner_radius > 0) {
        ude_color neutral = is_active ? compositor->theme->button
                                      : compositor->theme->title_background_inactive;
        ude_color glyph = is_active ? compositor->theme->text
                                    : compositor->theme->text_muted;
        ude_color close_background = is_active ? (ude_color){218, 68, 83}
                                               : compositor->theme->title_background_inactive;
        ude_color close_glyph = is_active ? (ude_color){252, 252, 252}
                                          : compositor->theme->text_muted;

        ude_compositor_draw_breeze_button(framebuffer, minimize_area, neutral, glyph, 1);
        ude_compositor_draw_breeze_button(framebuffer, maximize_area, neutral, glyph, 2);
        ude_compositor_draw_breeze_button(framebuffer, close_area, close_background, close_glyph,
                                          0);
    } else {
        /* MATE-style colored titlebar buttons: minimize amber, maximize green, close red. */
        ude_fb_fill_rect(framebuffer, close_area,
                         ude_compositor_title_button_fill(UDE_WM_HIT_CLOSE_BUTTON));
        ude_fb_fill_rect(framebuffer, maximize_area,
                         ude_compositor_title_button_fill(UDE_WM_HIT_MAXIMIZE_BUTTON));
        ude_fb_fill_rect(framebuffer, minimize_area,
                         ude_compositor_title_button_fill(UDE_WM_HIT_MINIMIZE_BUTTON));
        ude_compositor_draw_dot(framebuffer, close_area, (ude_color){255, 255, 255});
        ude_compositor_draw_dot(framebuffer, maximize_area, (ude_color){255, 255, 255});
        ude_compositor_draw_dot(framebuffer, minimize_area, (ude_color){255, 255, 255});
    }

    content_area = ude_wm_window_content_area(window);
    ude_fb_fill_rect(framebuffer, content_area, compositor->theme->window_background);

    if (window->title[0] != '\0') {
        int text_y = title_area.y + (title_area.height -
                                     ude_font_text_height(title_scale)) / 2;
        int available_width = close_area.x - title_area.x - 34;
        int maximum_characters = available_width / ude_font_advance(title_scale);
        char clipped_title[UDE_WINDOW_TITLE_CAPACITY];

        if (maximum_characters < 0)
            maximum_characters = 0;
        if (maximum_characters > UDE_WINDOW_TITLE_CAPACITY - 1)
            maximum_characters = UDE_WINDOW_TITLE_CAPACITY - 1;

        memcpy(clipped_title, window->title, (size_t)maximum_characters);
        clipped_title[maximum_characters] = '\0';
        {
            int text_width = ude_font_text_width(clipped_title, title_scale);
            int text_x = title_area.x + 22 + (available_width - text_width) / 2;
            if (text_x < title_area.x + 22) {
                text_x = title_area.x + 22;
            }
            ude_fb_draw_text(framebuffer, text_x, text_y, clipped_title, title_text_color,
                             title_scale, title_area);
        }
    }

    /* While a window is being dragged or resized, skip redrawing its
     * application content: the frame moves on every pointer event and the
     * content is restored by the full redraw on release. */
    {
        bool dragging = compositor->windows != NULL &&
                        compositor->windows->drag_mode != UDE_WM_DRAG_NONE &&
                        window == ude_wm_active_window(compositor->windows);

        if (window->draw != NULL && !dragging) {
            window->draw(window, framebuffer, content_area, window->application_context);
        } else if (dragging) {
            ude_fb_draw_text(framebuffer, content_area.x + 8, content_area.y + 8,
                             "Moving window...", compositor->theme->text_muted, 1,
                             content_area);
        }
    }

    ude_compositor_draw_resize_corner(framebuffer, window, compositor->theme->text_muted);
    ude_compositor_restore_rounded_corners(framebuffer, &corner_backup);
}

void ude_compositor_render(ude_compositor *compositor)
{
    ude_framebuffer *framebuffer;
    ude_rect screen_area;
    int window_count;

    if (compositor == NULL || compositor->framebuffer == NULL)
        return;

    framebuffer = compositor->framebuffer;
    screen_area = ude_rect_make(0, 0, framebuffer->width, framebuffer->height);

    if (compositor->draw_background != NULL)
        compositor->draw_background(compositor->background_context, framebuffer, screen_area);
    else
        ude_fb_fill_rect(framebuffer, screen_area, compositor->theme->desktop_bottom);

    window_count = compositor->windows != NULL
                       ? ude_wm_visible_window_count(compositor->windows)
                       : 0;
    for (int index = 0; index < window_count; index++)
        ude_compositor_draw_window_frame(compositor,
                                         ude_wm_visible_window_at(compositor->windows, index));

    if (compositor->draw_overlay != NULL)
        compositor->draw_overlay(compositor->overlay_context, framebuffer);

    compositor->full_redraw = false;
    compositor->damage_count = 0;
    compositor->frame_count++;
}
