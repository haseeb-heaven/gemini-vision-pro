/* ReUnix project code; not part of original Research Unix V7.
 * X11 wire protocol constants (core + SHAPE/RANDR/RENDER extension subsets)
 * shared by the ReUnix X11 display server and libX11 client library.
 * All integers on the wire are little-endian; requests and replies are
 * padded to 4-byte boundaries as required by the X11 protocol. */

#ifndef REUNIX_X11_WIRE_H
#define REUNIX_X11_WIRE_H

#include <stdint.h>

#define X11_SOCK_PATH "/usr/reunix-x11.sock"
#define X11_PROTO_MAJOR 11U
#define X11_PROTO_MINOR 0U
#define X11_RELEASE 11000000U
#define X11_VENDOR "ReUnix X11"
#define X11_ROOT_WINDOW 0x00000081U
#define X11_ROOT_VISUAL 0x00000021U
#define X11_DEFAULT_COLORMAP 0x00000020U
#define X11_ID_BASE 0x00200000U
#define X11_ID_MASK 0x001FFFFFU
#define X11_MAX_REQUEST_BYTES 65535U

/* Core request opcodes (X11 protocol chapter 7). */
#define X11_OP_CREATE_WINDOW        1
#define X11_OP_CHANGE_WINDOW_ATTRS  2
#define X11_OP_GET_WINDOW_ATTRS     3
#define X11_OP_DESTROY_WINDOW       4
#define X11_OP_DESTROY_SUBWINDOWS   5
#define X11_OP_CHANGE_SAVE_SET      6
#define X11_OP_REPARENT_WINDOW      7
#define X11_OP_MAP_WINDOW           8
#define X11_OP_MAP_SUBWINDOWS       9
#define X11_OP_UNMAP_WINDOW         10
#define X11_OP_UNMAP_SUBWINDOWS     11
#define X11_OP_CONFIGURE_WINDOW     12
#define X11_OP_CIRCULATE_WINDOW     13
#define X11_OP_GET_GEOMETRY         14
#define X11_OP_QUERY_TREE           15
#define X11_OP_INTERN_ATOM          16
#define X11_OP_GET_ATOM_NAME        17
#define X11_OP_CHANGE_PROPERTY      18
#define X11_OP_DELETE_PROPERTY      19
#define X11_OP_GET_PROPERTY         20
#define X11_OP_LIST_PROPERTIES      21
#define X11_OP_SET_SELECTION_OWNER  22
#define X11_OP_GET_SELECTION_OWNER  23
#define X11_OP_CONVERT_SELECTION    24
#define X11_OP_SEND_EVENT           25
#define X11_OP_GRAB_POINTER         26
#define X11_OP_UNGRAB_POINTER       27
#define X11_OP_GRAB_BUTTON          28
#define X11_OP_UNGRAB_BUTTON        29
#define X11_OP_CHANGE_ACTIVE_GRAB   30
#define X11_OP_GRAB_KEYBOARD        31
#define X11_OP_UNGRAB_KEYBOARD      32
#define X11_OP_GRAB_KEY             33
#define X11_OP_UNGRAB_KEY           34
#define X11_OP_ALLOW_EVENTS         35
#define X11_OP_GRAB_SERVER          36
#define X11_OP_UNGRAB_SERVER        37
#define X11_OP_QUERY_POINTER        38
#define X11_OP_GET_MOTION_EVENTS    39
#define X11_OP_TRANSLATE_COORDS     40
#define X11_OP_WARP_POINTER         41
#define X11_OP_SET_INPUT_FOCUS      42
#define X11_OP_GET_INPUT_FOCUS      43
#define X11_OP_QUERY_KEYMAP         44
#define X11_OP_OPEN_FONT            45
#define X11_OP_CLOSE_FONT           46
#define X11_OP_QUERY_FONT           47
#define X11_OP_QUERY_TEXT_EXTENTS   48
#define X11_OP_LIST_FONTS           49
#define X11_OP_LIST_FONTS_WITH_INFO 50
#define X11_OP_SET_FONT_PATH        51
#define X11_OP_GET_FONT_PATH        52
#define X11_OP_CREATE_PIXMAP        53
#define X11_OP_FREE_PIXMAP          54
#define X11_OP_CREATE_GC            55
#define X11_OP_CHANGE_GC            56
#define X11_OP_COPY_GC              57
#define X11_OP_SET_DASHES           58
#define X11_OP_SET_CLIP_RECTANGLES  59
#define X11_OP_FREE_GC              60
#define X11_OP_CLEAR_AREA           61
#define X11_OP_COPY_AREA            62
#define X11_OP_COPY_PLANE           63
#define X11_OP_POLY_POINT           64
#define X11_OP_POLY_LINE            65
#define X11_OP_POLY_SEGMENT         66
#define X11_OP_POLY_RECTANGLE       67
#define X11_OP_POLY_ARC             68
#define X11_OP_FILL_POLY            69
#define X11_OP_POLY_FILL_RECTANGLE  70
#define X11_OP_POLY_FILL_ARC        71
#define X11_OP_PUT_IMAGE            72
#define X11_OP_GET_IMAGE            73
#define X11_OP_POLY_TEXT8           74
#define X11_OP_POLY_TEXT16          75
#define X11_OP_IMAGE_TEXT8          76
#define X11_OP_IMAGE_TEXT16         77
#define X11_OP_CREATE_COLORMAP      78
#define X11_OP_FREE_COLORMAP        79
#define X11_OP_COPY_COLORMAP        80
#define X11_OP_INSTALL_COLORMAP     81
#define X11_OP_UNINSTALL_COLORMAP   82
#define X11_OP_LIST_INSTALLED_CMAPS 83
#define X11_OP_ALLOC_COLOR          84
#define X11_OP_ALLOC_NAMED_COLOR    85
#define X11_OP_ALLOC_COLOR_CELLS    86
#define X11_OP_ALLOC_COLOR_PLANES   87
#define X11_OP_FREE_COLORS          88
#define X11_OP_STORE_COLORS         89
#define X11_OP_STORE_NAMED_COLOR    90
#define X11_OP_QUERY_COLORS         91
#define X11_OP_LOOKUP_COLOR         92
#define X11_OP_CREATE_CURSOR        93
#define X11_OP_CREATE_GLYPH_CURSOR  94
#define X11_OP_FREE_CURSOR          95
#define X11_OP_RECOLOR_CURSOR       96
#define X11_OP_QUERY_BEST_SIZE      97
#define X11_OP_QUERY_EXTENSION      98
#define X11_OP_LIST_EXTENSIONS      99
#define X11_OP_CHANGE_KEYBOARD_MAP  100
#define X11_OP_GET_KEYBOARD_MAP     101
#define X11_OP_CHANGE_KEYBOARD_CTRL 102
#define X11_OP_GET_KEYBOARD_CTRL    103
#define X11_OP_BELL                 104
#define X11_OP_CHANGE_POINTER_CTRL  105
#define X11_OP_GET_POINTER_CTRL     106
#define X11_OP_SET_SCREEN_SAVER     107
#define X11_OP_GET_SCREEN_SAVER     108
#define X11_OP_CHANGE_HOSTS         109
#define X11_OP_LIST_HOSTS           110
#define X11_OP_SET_ACCESS_CONTROL   111
#define X11_OP_SET_CLOSE_DOWN_MODE  112
#define X11_OP_KILL_CLIENT          113
#define X11_OP_ROTATE_PROPERTIES    114
#define X11_OP_FORCE_SCREEN_SAVER   115
#define X11_OP_SET_POINTER_MAP      116
#define X11_OP_GET_POINTER_MAP      117
#define X11_OP_SET_MODIFIER_MAP     118
#define X11_OP_GET_MODIFIER_MAP     119
#define X11_OP_NO_OPERATION         127

/* Core event codes. */
#define X11_EV_ERROR                 0
#define X11_EV_REPLY                 1
#define X11_EV_KEY_PRESS             2
#define X11_EV_KEY_RELEASE           3
#define X11_EV_BUTTON_PRESS          4
#define X11_EV_BUTTON_RELEASE        5
#define X11_EV_MOTION_NOTIFY         6
#define X11_EV_ENTER_NOTIFY          7
#define X11_EV_LEAVE_NOTIFY          8
#define X11_EV_FOCUS_IN              9
#define X11_EV_FOCUS_OUT             10
#define X11_EV_KEYMAP_NOTIFY         11
#define X11_EV_EXPOSE                12
#define X11_EV_GRAPHICS_EXPOSE       13
#define X11_EV_NO_EXPOSE             14
#define X11_EV_VISIBILITY_NOTIFY     15
#define X11_EV_CREATE_NOTIFY         16
#define X11_EV_DESTROY_NOTIFY        17
#define X11_EV_UNMAP_NOTIFY          18
#define X11_EV_MAP_NOTIFY            19
#define X11_EV_MAP_REQUEST           20
#define X11_EV_REPARENT_NOTIFY       21
#define X11_EV_CONFIGURE_NOTIFY      22
#define X11_EV_CONFIGURE_REQUEST     23
#define X11_EV_GRAVITY_NOTIFY        24
#define X11_EV_RESIZE_REQUEST        25
#define X11_EV_CIRCULATE_NOTIFY      26
#define X11_EV_CIRCULATE_REQUEST     27
#define X11_EV_PROPERTY_NOTIFY       28
#define X11_EV_SELECTION_CLEAR       29
#define X11_EV_SELECTION_REQUEST     30
#define X11_EV_SELECTION_NOTIFY      31
#define X11_EV_COLORMAP_NOTIFY       32
#define X11_EV_CLIENT_MESSAGE        33
#define X11_EV_MAPPING_NOTIFY        34
#define X11_EV_GENERIC_EVENT         35

/* Event masks (core). */
#define X11_MASK_KEY_PRESS        0x00000001U
#define X11_MASK_KEY_RELEASE      0x00000002U
#define X11_MASK_BUTTON_PRESS     0x00000004U
#define X11_MASK_BUTTON_RELEASE   0x00000008U
#define X11_MASK_ENTER_WINDOW     0x00000010U
#define X11_MASK_LEAVE_WINDOW     0x00000020U
#define X11_MASK_POINTER_MOTION   0x00000040U
#define X11_MASK_POINTER_MOTION_HINT 0x00000080U
#define X11_MASK_BUTTON1_MOTION   0x00000100U
#define X11_MASK_BUTTON2_MOTION   0x00000200U
#define X11_MASK_BUTTON3_MOTION   0x00000400U
#define X11_MASK_BUTTON_MOTION    0x00000800U
#define X11_MASK_KEYMAP_STATE     0x00001000U
#define X11_MASK_EXPOSURE         0x00008000U
#define X11_MASK_VISIBILITY_CHANGE 0x00010000U
#define X11_MASK_STRUCTURE_NOTIFY 0x00020000U
#define X11_MASK_RESIZE_REDIRECT  0x00040000U
#define X11_MASK_SUBSTRUCTURE_NOTIFY 0x00080000U
#define X11_MASK_SUBSTRUCTURE_REDIRECT 0x00100000U
#define X11_MASK_FOCUS_CHANGE     0x00200000U
#define X11_MASK_PROPERTY_CHANGE  0x00400000U
#define X11_MASK_COLOR_MAP_CHANGE 0x00800000U
#define X11_MASK_OWNER_GRAB_BUTTON 0x01000000U

/* CreateWindow / ChangeWindowAttributes value-mask bits, in wire order. */
#define X11_CW_BACK_PIXMAP       0x00000001U
#define X11_CW_BACK_PIXEL        0x00000002U
#define X11_CW_BORDER_PIXMAP     0x00000004U
#define X11_CW_BORDER_PIXEL      0x00000008U
#define X11_CW_BIT_GRAVITY       0x00000010U
#define X11_CW_WIN_GRAVITY       0x00000020U
#define X11_CW_BACKING_STORE     0x00000040U
#define X11_CW_BACKING_PLANES    0x00000080U
#define X11_CW_BACKING_PIXEL     0x00000100U
#define X11_CW_OVERRIDE_REDIRECT 0x00000200U
#define X11_CW_SAVE_UNDER        0x00000400U
#define X11_CW_EVENT_MASK        0x00000800U
#define X11_CW_DONT_PROPAGATE    0x00001000U
#define X11_CW_COLORMAP          0x00002000U
#define X11_CW_CURSOR            0x00004000U

/* ConfigureWindow value-mask bits. */
#define X11_CFG_X           0x0001U
#define X11_CFG_Y           0x0002U
#define X11_CFG_WIDTH       0x0004U
#define X11_CFG_HEIGHT      0x0008U
#define X11_CFG_BORDER_WIDTH 0x0010U
#define X11_CFG_SIBLING     0x0020U
#define X11_CFG_STACK_MODE  0x0040U

/* GC value-mask bits. */
#define X11_GC_FUNCTION       0x00000001U
#define X11_GC_PLANE_MASK     0x00000002U
#define X11_GC_FOREGROUND     0x00000004U
#define X11_GC_BACKGROUND     0x00000008U
#define X11_GC_LINE_WIDTH     0x00000010U
#define X11_GC_LINE_STYLE     0x00000020U
#define X11_GC_CAP_STYLE      0x00000040U
#define X11_GC_JOIN_STYLE     0x00000080U
#define X11_GC_FILL_STYLE     0x00000100U
#define X11_GC_FILL_RULE      0x00000200U
#define X11_GC_TILE           0x00000400U
#define X11_GC_STIPPLE        0x00000800U
#define X11_GC_TILE_STIPPLE_X 0x00001000U
#define X11_GC_TILE_STIPPLE_Y 0x00002000U
#define X11_GC_FONT           0x00004000U
#define X11_GC_SUBWINDOW_MODE 0x00008000U
#define X11_GC_GRAPHICS_EXPOSURES 0x00010000U
#define X11_GC_CLIP_X         0x00020000U
#define X11_GC_CLIP_Y         0x00040000U
#define X11_GC_CLIP_MASK      0x00080000U
#define X11_GC_DASH_OFFSET    0x00100000U
#define X11_GC_DASHES         0x00200000U
#define X11_GC_ARC_MODE       0x00400000U

/* Predefined atom numbers. */
#define X11_ATOM_PRIMARY 1U
#define X11_ATOM_STRING 31U
#define X11_ATOM_WM_NAME 39U
#define X11_ATOM_WM_NORMAL_HINTS 40U
#define X11_ATOM_CUT_BUFFER0 9U
#define X11_ATOM_WM_PROTOCOLS_INDEX 60U
#define X11_ATOM_NOTICE 62U

/* Error codes. */
#define X11_ERR_REQUEST 0
#define X11_ERR_VALUE 1
#define X11_ERR_WINDOW 2
#define X11_ERR_PIXMAP 3
#define X11_ERR_ATOM 4
#define X11_ERR_CURSOR 5
#define X11_ERR_FONT 6
#define X11_ERR_MATCH 7
#define X11_ERR_DRAWABLE 8
#define X11_ERR_ACCESS 9
#define X11_ERR_ALLOC 10
#define X11_ERR_COLORMAP 11
#define X11_ERR_G_CONTEXT 12
#define X11_ERR_ID_CHOICE 13
#define X11_ERR_NAME 14
#define X11_ERR_LENGTH 15
#define X11_ERR_IMPLEMENTATION 17

/* Extension major opcodes assigned by this server. */
#define X11_EXT_SHAPE_OPCODE 128
#define X11_EXT_SHAPE_EVENT_BASE 64
#define X11_EXT_SHAPE_ERROR_BASE 128
#define X11_EXT_RANDR_OPCODE 140
#define X11_EXT_RANDR_EVENT_BASE 65
#define X11_EXT_RANDR_ERROR_BASE 140
#define X11_EXT_RENDER_OPCODE 142
#define X11_EXT_RENDER_EVENT_BASE 66
#define X11_EXT_RENDER_ERROR_BASE 142

/* SHAPE minor opcodes and kinds. */
#define X11_SHAPE_QUERY_VERSION 0
#define X11_SHAPE_RECTANGLES 1
#define X11_SHAPE_MASK 2
#define X11_SHAPE_COMBINE 3
#define X11_SHAPE_OFFSET 4
#define X11_SHAPE_QUERY_EXTENTS 5
#define X11_SHAPE_SELECT_INPUT 6
#define X11_SHAPE_INPUT_SELECTED 7
#define X11_SHAPE_GET_RECTANGLES 8
#define X11_SHAPE_BOUNDING 0
#define X11_SHAPE_CLIP 1
#define X11_SHAPE_INPUT 2
#define X11_SHAPE_SET 0
#define X11_SHAPE_UNION 1
#define X11_SHAPE_INTERSECT 2
#define X11_SHAPE_SUBTRACT 3
#define X11_SHAPE_INVERT 4

/* RANDR minor opcodes. */
#define X11_RANDR_QUERY_VERSION 0
#define X11_RANDR_SET_SCREEN_CONFIG 2
#define X11_RANDR_SELECT_INPUT 4
#define X11_RANDR_GET_SCREEN_INFO 5
#define X11_RANDR_GET_SCREEN_SIZE_RANGE 6
#define X11_RANDR_GET_SCREEN_RESOURCES 8
#define X11_RANDR_GET_CRTC_INFO 20
#define X11_RANDR_SET_CRTC_CONFIG 21
#define X11_RANDR_GET_SCREEN_RESOURCES_CURRENT 25

/* RENDER minor opcodes (subset). */
#define X11_RENDER_QUERY_VERSION 0
#define X11_RENDER_QUERY_PICT_FORMATS 1
#define X11_RENDER_CREATE_PICTURE 4
#define X11_RENDER_FREE_PICTURE 7
#define X11_RENDER_COMPOSITE 8
#define X11_RENDER_CREATE_GLYPHSET 17
#define X11_RENDER_FREE_GLYPHSET 19
#define X11_RENDER_ADD_GLYPH 20
#define X11_RENDER_COMPOSITE_TEXT8 23
#define X11_RENDER_COMPOSITE_TEXT16 24
#define X11_RENDER_COMPOSITE_TEXT32 25
#define X11_RENDER_FILL_RECTANGLES 26

/* Input modifier state bits in events. */
#define X11_STATE_SHIFT   0x0001U
#define X11_STATE_LOCK    0x0002U
#define X11_STATE_CONTROL 0x0004U
#define X11_STATE_MOD1    0x0008U

/* ---- wire helpers (little-endian) ---- */

static inline uint16_t xw_u16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0]) | ((uint16_t)p[1] << 8));
}

static inline int16_t xw_i16(const uint8_t *p)
{
    return (int16_t)xw_u16(p);
}

static inline uint32_t xw_u32(const uint8_t *p)
{
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void xw_put16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)((v >> 8) & 0xffU);
}

static inline void xw_put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)((v >> 8) & 0xffU);
    p[2] = (uint8_t)((v >> 16) & 0xffU);
    p[3] = (uint8_t)((v >> 24) & 0xffU);
}

static inline uint32_t xw_pad4(uint32_t n)
{
    return (n + 3U) & ~3U;
}

/* ---- keyboard keymap (PC set-1 scancodes, keycode = scancode + 8) ---- */

static const uint32_t x11_keysym_unshifted[0x59] = {
    0x0000U, 0x0000U, 0x0031U, 0x0032U, 0x0033U, 0x0034U, 0x0035U, 0x0036U,
    0x0037U, 0x0038U, 0x0039U, 0x0030U, 0x0000U, 0x0000U, 0xff08U, 0xff09U,
    0x0071U, 0x0077U, 0x0065U, 0x0072U, 0x0074U, 0x0079U, 0x0075U, 0x0069U,
    0x006fU, 0x0070U, 0x005bU, 0x005dU, 0xff0dU, 0xffe3U, 0x0061U, 0x0073U,
    0x0064U, 0x0066U, 0x0067U, 0x0068U, 0x006aU, 0x006bU, 0x006cU, 0x0000U,
    0x0000U, 0x0000U, 0xffe1U, 0x0000U, 0x007aU, 0x0078U, 0x0063U, 0x0076U,
    0x0062U, 0x006eU, 0x006dU, 0x0000U, 0x0000U, 0x0000U, 0xffe2U, 0xffaaU,
    0xffe9U, 0x0000U, 0xffe5U, 0xffbeU, 0xffbfU, 0xffc0U, 0xffc1U, 0xffc2U,
    0xffc3U, 0xffc4U, 0xffc5U, 0xffc6U, 0xffc7U, 0x0000U, 0x0000U, 0xff50U,
    0xff52U, 0xff55U, 0x0000U, 0xff51U, 0x0000U, 0xff53U, 0x0000U, 0xff57U,
    0xff54U, 0xff56U, 0xff63U, 0xffffU, 0x0000U, 0x0000U, 0x0000U, 0xffefU,
    0xfff0U,
};

static const uint32_t x11_keysym_shifted[0x59] = {
    0x0000U, 0x0000U, 0x0021U, 0x0040U, 0x0023U, 0x0024U, 0x0025U, 0x005eU,
    0x0026U, 0x002aU, 0x0028U, 0x0029U, 0x0000U, 0x0000U, 0xff08U, 0xff09U,
    0x0051U, 0x0057U, 0x0045U, 0x0052U, 0x0054U, 0x0059U, 0x0055U, 0x0049U,
    0x004fU, 0x0050U, 0x007bU, 0x007dU, 0xff0dU, 0xffe3U, 0x0041U, 0x0053U,
    0x0044U, 0x0046U, 0x0047U, 0x0048U, 0x004aU, 0x004bU, 0x004cU, 0x0000U,
    0x0000U, 0x0000U, 0xffe1U, 0x0000U, 0x005aU, 0x0058U, 0x0043U, 0x0056U,
    0x0042U, 0x004eU, 0x004dU, 0x0000U, 0x0000U, 0x0000U, 0xffe2U, 0xffaaU,
    0xffe9U, 0x0000U, 0xffe5U, 0xffbeU, 0xffbfU, 0xffc0U, 0xffc1U, 0xffc2U,
    0xffc3U, 0xffc4U, 0xffc5U, 0xffc6U, 0xffc7U, 0x0000U, 0x0000U, 0xff50U,
    0xff52U, 0xff55U, 0x0000U, 0xff51U, 0x0000U, 0xff53U, 0x0000U, 0xff57U,
    0xff54U, 0xff56U, 0xff63U, 0xffffU, 0x0000U, 0x0000U, 0x0000U, 0xffefU,
    0xfff0U,
};

static inline uint32_t x11_keycode_to_keysym(uint8_t keycode, uint16_t state)
{
    uint8_t scan;
    if (keycode < 8U || keycode > 0x7fU)
        return 0;
    scan = (uint8_t)(keycode - 8U);
    if (scan >= 0x59U)
        return 0;
    if ((state & X11_STATE_SHIFT) != 0U)
        return x11_keysym_shifted[scan];
    return x11_keysym_unshifted[scan];
}

static inline int x11_keysym_to_ascii(uint32_t ks, char *out, uint16_t state)
{
    int shift = (state & X11_STATE_SHIFT) != 0;

    if (ks == 0xff0dU) { out[0] = '\n'; return 1; }
    if (ks == 0xff08U) { out[0] = '\b'; return 1; }
    if (ks == 0xff09U) { out[0] = '\t'; return 1; }
    if (ks == 0xff1bU) { out[0] = 27; return 1; }
    if (ks == 0xffffU) { out[0] = 127; return 1; }
    if (ks >= 0x20U && ks <= 0x7eU) {
        if (!shift && ks >= 'A' && ks <= 'Z') {
            out[0] = (char)(ks - 'A' + 'a');
        } else {
            out[0] = (char)ks;
        }
        return 1;
    }
    if (ks >= 0xa0U && ks <= 0xffU) {
        out[0] = (char)ks;
        return 1;
    }
    return 0;
}

static inline uint8_t x11_keysym_to_keycode(uint32_t ks)
{
    for (int kc = 8U; kc <= 0x70U; kc++) {
        if (x11_keycode_to_keysym(kc, 0U) == ks)
            return kc;
        if (x11_keycode_to_keysym(kc, X11_STATE_SHIFT) == ks)
            return kc;
    }
    return 0;
}

#endif
