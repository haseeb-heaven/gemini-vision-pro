/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_XLIB_H
#define _TRUEUNIX_X11_XLIB_H

#include <X11/X.h>
#include <X11/keysym.h>
#include <stddef.h>

#define FirstExtensionError 128
#define LastExtensionError 255

typedef char *XPointer;
typedef struct {
    short x;
    short y;
} XPoint;
typedef struct {
    short x1;
    short y1;
    short x2;
    short y2;
} XSegment;
typedef struct {
    short x;
    short y;
    unsigned short width;
    unsigned short height;
} XArc;
typedef struct _XExtData {
    int number;
    struct _XExtData *next;
    int (*free_private)(struct _XExtData *extension);
    XPointer private_data;
} XExtData;
typedef struct _XRegion *Region;
typedef struct {
    short lbearing;
    short rbearing;
    short width;
    short ascent;
    short descent;
    unsigned short attributes;
} XCharStruct;
typedef struct {
    Atom name;
    unsigned long card32;
} XFontProp;
typedef struct {
    XExtData *ext_data;
    Font fid;
    unsigned int direction;
    unsigned int min_char_or_byte2;
    unsigned int max_char_or_byte2;
    unsigned int min_byte1;
    unsigned int max_byte1;
    Bool all_chars_exist;
    unsigned int default_char;
    int n_properties;
    XFontProp *properties;
    XCharStruct min_bounds;
    XCharStruct max_bounds;
    XCharStruct *per_char;
    int ascent;
    int descent;
} XFontStruct;
#define NoSymbol 0L
#define XNoMemory -1
#define XLocaleNotSupported -2
#define XConverterNotFound -3
#define RevertToNone 0
#define RevertToPointerRoot 1
#define RevertToParent 2
typedef struct _XDisplay Display;
typedef struct _XScreen Screen;
typedef struct _XImage {
    int width;
    int height;
    int xoffset;
    int format;
    char *data;
    int byte_order;
    int bitmap_unit;
    int bitmap_bit_order;
    int bitmap_pad;
    int depth;
    int bytes_per_line;
    int bits_per_pixel;
    unsigned long red_mask;
    unsigned long green_mask;
    unsigned long blue_mask;
    void *obdata;
    struct funcs {
        void *create_image;
        int (*destroy_image)(struct _XImage *);
        unsigned long (*get_pixel)(struct _XImage *, int, int);
        int (*put_pixel)(struct _XImage *, int, int, unsigned long);
        struct _XImage *(*sub_image)(struct _XImage *, int, int, unsigned int, unsigned int);
        int (*add_pixel)(struct _XImage *, long);
    } f;
} XImage;
typedef struct _XVisual {
    VisualID visualid;
    int class;
    unsigned long red_mask;
    unsigned long green_mask;
    unsigned long blue_mask;
    int bits_per_rgb;
    int map_entries;
} Visual;
typedef struct _XGC *GC;
typedef struct _XRRScreenConfiguration XRRScreenConfiguration;
typedef struct _XRRModeInfo XRRModeInfo;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
} XAnyEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    Window root;
    Window subwindow;
    Time time;
    int x, y;
    int x_root, y_root;
    unsigned int state;
    unsigned int keycode;
    Bool same_screen;
} XKeyEvent;
typedef XKeyEvent XKeyPressedEvent;
typedef XKeyEvent XKeyReleasedEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    Window root;
    Window subwindow;
    Time time;
    int x, y;
    int x_root, y_root;
    unsigned int state;
    unsigned int button;
    Bool same_screen;
} XButtonEvent;
typedef XButtonEvent XButtonPressedEvent;
typedef XButtonEvent XButtonReleasedEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    Window root;
    Window subwindow;
    Time time;
    int x, y;
    int x_root, y_root;
    unsigned int state;
    char is_hint;
    Bool same_screen;
} XMotionEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    int x, y;
    int width, height;
    int count;
} XExposeEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window event;
    Window window;
    Bool override_redirect;
} XMapEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window event;
    Window window;
    Bool from_configure;
} XUnmapEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window event;
    Window window;
} XDestroyWindowEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window event;
    Window window;
    int x, y;
    int width, height;
    int border_width;
    Window above;
    Bool override_redirect;
} XConfigureEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    Atom atom;
    Time time;
    int state;
} XPropertyEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    int mode;
    int detail;
} XFocusChangeEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    int state;
} XVisibilityEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    Atom message_type;
    int format;
    union {
        char b[20];
        short s[10];
        long l[5];
    } data;
} XClientMessageEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window owner;
    Window requestor;
    Atom selection;
    Atom target;
    Atom property;
    Time time;
} XSelectionRequestEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window requestor;
    Atom selection;
    Atom target;
    Atom property;
    Time time;
} XSelectionEvent;

typedef struct {
    int type;
    uint32_t serial;
    Bool send_event;
    Display *display;
    Window window;
    Atom selection;
    Time time;
} XSelectionClearEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    int extension;
    int evtype;
    unsigned int cookie;
    void *data;
} XGenericEventCookie;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    Window root;
    Window subwindow;
    Time time;
    int x, y;
    int x_root, y_root;
    int mode;
    int detail;
    Bool same_screen;
    Bool focus;
    unsigned int state;
    unsigned int width, height;
} XCrossingEvent;


typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window parent;
    Window window;
    int x, y;
    int width, height;
    int border_width;
    Bool override_redirect;
} XCreateWindowEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window parent;
    Window window;
} XMapRequestEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window event;
    Window window;
    Window parent;
    int x, y;
    Bool override_redirect;
} XReparentEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window event;
    Window window;
    int x, y;
} XGravityEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window event;
    Window window;
    int place;
} XCirculateEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window parent;
    Window window;
    int place;
} XCirculateRequestEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window parent;
    Window window;
    int x, y;
    int width, height;
    int border_width;
    Window above;
    int detail;
    unsigned long value_mask;
} XConfigureRequestEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    unsigned int width, height;
} XResizeRequestEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Drawable drawable;
    int x, y;
    int width, height;
    int count;
    int major_code;
    int minor_code;
} XGraphicsExposeEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Drawable drawable;
    int major_code;
    int minor_code;
} XNoExposeEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    unsigned char key_vector[32];
} XKeymapEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    Window request;
    int first_keycode;
    int count;
} XMappingEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    Colormap colormap;
    Bool new;
    int state;
} XColormapEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    int extension;
    int evtype;
} XGenericEvent;

typedef union _XEvent {
    int type;
    XAnyEvent xany;
    XKeyEvent xkey;
    XButtonEvent xbutton;
    XMotionEvent xmotion;
    XCreateWindowEvent xcreatewindow;
    XMapRequestEvent xmaprequest;
    XReparentEvent xreparent;
    XGravityEvent xgravity;
    XCirculateEvent xcirculate;
    XCirculateRequestEvent xcirculaterequest;
    XConfigureRequestEvent xconfigurerequest;
    XResizeRequestEvent xresizerequest;
    XGraphicsExposeEvent xgraphicsexpose;
    XNoExposeEvent xnoexpose;
    XKeymapEvent xkeymap;
    XMappingEvent xmapping;
    XColormapEvent xcolormap;
    XGenericEvent xgeneric;
    XCrossingEvent xcrossing;
    XGenericEventCookie xcookie;
    XExposeEvent xexpose;
    XMapEvent xmap;
    XUnmapEvent xunmap;
    XDestroyWindowEvent xdestroywindow;
    XConfigureEvent xconfigure;
    XPropertyEvent xproperty;
    XFocusChangeEvent xfocus;
    XVisibilityEvent xvisibility;
    XClientMessageEvent xclient;
    XSelectionRequestEvent xselectionrequest;
    XSelectionEvent xselection;
    XSelectionClearEvent xselectionclear;
    int32_t pad[36];
} XEvent;

typedef struct {
    uint32_t function;
    uint32_t plane_mask;
    uint32_t foreground;
    uint32_t background;
    int line_width;
    int arc_mode;
    Pixmap tile;
    Pixmap stipple;
    Font font;
    int subwindow_mode;
    int graphics_exposures;
    int clip_x_origin;
    int clip_y_origin;
    Pixmap clip_mask;
    int fill_style;
    int fill_rule;
    int cap_style;
    int join_style;
    int line_style;
    char dashes;
} XGCValues;

typedef struct {
    int x, y;
    int width, height;
    int border_width;
    int depth;
    Visual *visual;
    VisualID visualid;
    Window root;
    Screen *screen;
    int c_class;
    int map_state;
    int override_redirect;
    int win_gravity;
    long your_event_mask;
    long all_event_masks;
    Colormap colormap;
} XWindowAttributes;

#define USPosition (1L << 0)
#define USSize (1L << 1)
#define PPosition (1L << 2)
#define PSize (1L << 3)
#define PMinSize (1L << 4)
#define PMaxSize (1L << 5)
#define PResizeInc (1L << 6)
#define PAspect (1L << 7)
#define PBaseSize (1L << 8)
#define PWinGravity (1L << 9)
#define PAllHints (PPosition|PSize|PMinSize|PMaxSize|PResizeInc|PAspect)
#define VisualIDMask (1L << 0)
#define VisualScreenMask (1L << 1)
#define VisualDepthMask (1L << 2)
#define VisualClassMask (1L << 3)
#define VisualRedMaskMask (1L << 4)
#define VisualGreenMaskMask (1L << 5)
#define VisualBlueMaskMask (1L << 6)
#define VisualColormapSizeMask (1L << 7)
#define VisualBitsPerRGBMask (1L << 8)
#define VisualAllMask (1L << 9)

typedef struct {
    int key_click_percent;
    int bell_percent;
    int bell_pitch;
    int bell_duration;
    int led;
    int led_mode;
    int key;
    int auto_repeat_mode;
} XKeyboardControl;

typedef struct {
    int key_click_percent;
    int bell_percent;
    unsigned int bell_pitch, bell_duration;
    unsigned long led_mask;
    int global_auto_repeat;
    char auto_repeats[32];
} XKeyboardState;

typedef struct {
    long flags;
    int x, y;
    int width, height;
    int min_width, min_height;
    int max_width, max_height;
    int width_inc, height_inc;
    struct { int x, y; } min_aspect, max_aspect;
    int base_width, base_height;
    int win_gravity;
} XSizeHints;

typedef struct {
    Time time;
    short x;
    short y;
} XTimeCoord;

typedef struct {
    Pixmap background_pixmap;
    unsigned long background_pixel;
    Pixmap border_pixmap;
    unsigned long border_pixel;
    int bit_gravity;
    int win_gravity;
    int backing_store;
    unsigned long backing_planes;
    unsigned long backing_pixel;
    Bool save_under;
    long event_mask;
    long do_not_propagate_mask;
    Bool override_redirect;
    Colormap colormap;
    Cursor cursor;
} XSetWindowAttributes;

typedef struct {
    char *res_name;
    char *res_class;
} XClassHint;

typedef struct {
    unsigned long flags;
    Bool input;
    int initial_state;
    Pixmap icon_pixmap;
    Window icon_window;
    int icon_x;
    int icon_y;
    Pixmap icon_mask;
    Window window_group;
} XWMHints;

typedef struct {
    Visual *visual;
    VisualID visualid;
    int screen;
    int depth;
    int class;
    unsigned long red_mask;
    unsigned long green_mask;
    unsigned long blue_mask;
    int colormap_size;
    int bits_per_rgb;
} XVisualInfo;

typedef struct {
    int depth;
    int nvisuals;
    Visual *visuals;
} Depth;

struct _XScreen {
    Display *display;
    Window root;
    int width;
    int height;
    int mwidth;
    int mheight;
    int mm_width;
    int mm_height;
    int ndepths;
    Depth *depths;
    int root_depth;
    Visual *root_visual;
    int default_gc;
    Colormap cmap;
    int white_pixel;
    int black_pixel;
    int min_maps;
    int max_maps;
    int backing_store;
};

typedef struct {
    unsigned char byte1;
    unsigned char byte2;
} XChar2b;

typedef struct {
    GlyphSet glyphset;
    _Xconst char *chars;
    int nchars;
    int xOff;
    int yOff;
} XGlyphElt8;

typedef struct {
    GlyphSet glyphset;
    _Xconst unsigned short *chars;
    int nchars;
    int xOff;
    int yOff;
} XGlyphElt16;

typedef struct {
    GlyphSet glyphset;
    _Xconst unsigned int *chars;
    int nchars;
    int xOff;
    int yOff;
} XGlyphElt32;

typedef struct {
    int type;
    Display *display;
    XID resourceid;
    unsigned long serial;
    unsigned char error_code;
    unsigned char request_code;
    unsigned char minor_code;
} XErrorEvent;

typedef int (*XErrorHandler)(Display *display, XErrorEvent *event);

typedef struct {
    int extension;
    int major_opcode;
    int first_event;
    int first_error;
} XExtCodes;

typedef struct {
    unsigned long pixel;
    unsigned short red;
    unsigned short green;
    unsigned short blue;
    char flags;
    char pad;
} XColor;

#define AllPlanes (~0UL)
#define PolyModePrecise 0
#define PolyModeImprecise 1
#define GrabSuccess 0
#define AlreadyGrabbed 1
#define GrabInvalidTime 2
#define GrabNotViewable 3
#define GrabFrozen 4
#define GrabModeSync 0
#define GrabModeAsync 1
#define ClipByChildren 0
#define IncludeInferiors 1
#define DefaultScreen(dpy) XDefaultScreen(dpy)
#define DisplayOfScreen(s) ((s)->display)
#define DefaultDepthOfScreen(s) ((s)->root_depth)
#define DefaultVisualOfScreen(s) ((s)->root_visual)
#define RootWindowOfScreen(s) ((s)->root)
#define RootWindow(dpy, scr) XRootWindow(dpy, scr)
#define DefaultColormap(dpy, scr) XDefaultColormap(dpy, scr)
#define DefaultDepth(dpy, scr) 24
#define DisplayString(dpy) "reunix:0"
#define WidthOfScreen(s) ((s)->width)
#define HeightOfScreen(s) ((s)->height)

Display *XOpenDisplay(const char *display_name);
int XCloseDisplay(Display *display);
int XDefaultScreen(Display *display);
Screen *XDefaultScreenOfDisplay(Display *display);
int ScreenCount(Display *display);
Screen *ScreenOfDisplay(Display *display, int screen_number);
Screen *XScreenOfDisplay(Display *display, int screen_number);
Visual *XDefaultVisual(Display *display, int screen_number);
int XDefaultDepth(Display *display, int screen_number);
int XQueryColors(Display *display, Colormap colormap, XColor *defs, int ncolors);
Window XRootWindow(Display *display, int screen_number);
Colormap XDefaultColormap(Display *display, int screen_number);
uint32_t XBlackPixel(Display *display, int screen_number);
uint32_t XWhitePixel(Display *display, int screen_number);
int XDisplayWidth(Display *display, int screen_number);
char *ServerVendor(Display *display);
int BitmapBitOrder(Display *display);
long XMaxRequestSize(Display *display);
long XExtendedMaxRequestSize(Display *display);
int BitmapPad(Display *display);
int ImageByteOrder(Display *display);
char *XGetDefault(Display *display, const char *program, const char *option);
void *XESetCloseDisplay(Display *display, int code, void *proc);
XErrorHandler XSetErrorHandler(XErrorHandler handler);
KeySym XKeycodeToKeysym(Display *display, KeyCode keycode, int index);
int XGetTransientForHint(Display *display, Window w, Window *prop_return);
XExtCodes *XAddExtension(Display *display);
int XScreenNumberOfScreen(Screen *screen);
int VendorRelease(Display *display);
int XDisplayHeight(Display *display, int screen_number);

Window XCreateWindow(Display *display, Window parent, int x, int y,
                     unsigned int width, unsigned int height, unsigned int border_width,
                     int depth, unsigned int wclass, void *visual,
                     unsigned long valuemask, void *attributes);
Window XCreateSimpleWindow(Display *display, Window parent,
                           int x, int y,
                           unsigned int width, unsigned int height,
                           unsigned int border_width,
                           uint32_t border, uint32_t background);
int XDestroyWindow(Display *display, Window w);
int XDestroySubwindows(Display *display, Window w);
int XMapWindow(Display *display, Window w);
int XMapSubwindows(Display *display, Window w);
int XUnmapWindow(Display *display, Window w);
int XMoveWindow(Display *display, Window w, int x, int y);
int XResizeWindow(Display *display, Window w, unsigned int width, unsigned int height);
int XMoveResizeWindow(Display *display, Window w, int x, int y,
                      unsigned int width, unsigned int height);
int XRaiseWindow(Display *display, Window w);
int XLowerWindow(Display *display, Window w);
int XConfigureWindow(Display *display, Window w, unsigned int value_mask, void *values);
int XReparentWindow(Display *display, Window w, Window parent, int x, int y);
int XStoreName(Display *display, Window w, const char *window_name);
int XFetchName(Display *display, Window w, char **window_name_return);
XWMHints *XGetWMHints(Display *display, Window w);
int XMapRaised(Display *display, Window w);
int XGetClassHint(Display *display, Window w, XClassHint *class_hints);
Display *XDisplayOfScreen(Screen *screen);
int XSelectInput(Display *display, Window w, long event_mask);
int XClearWindow(Display *display, Window w);
int XClearArea(Display *display, Window w, int x, int y,
               unsigned int width, unsigned int height, Bool exposures);
int XGetGeometry(Display *display, Drawable d, Window *root_return, int *x_return,
                 int *y_return, unsigned int *width_return, unsigned int *height_return,
                 unsigned int *border_width_return, unsigned int *depth_return);
int XGetWindowAttributes(Display *display, Window w, XWindowAttributes *attributes);
int XQueryTree(Display *display, Window w, Window *root_return, Window *parent_return,
               Window **children_return, unsigned int *nchildren_return);
int XTranslateCoordinates(Display *display, Window src, Window dst, int src_x, int src_y,
                          int *dest_x, int *dest_y, Window *child_return);
int XWarpPointer(Display *display, Window src, Window dst, int src_x, int src_y,
                 unsigned int src_width, unsigned int src_height, int dest_x, int dest_y);
int XSetInputFocus(Display *display, Window focus, int revert_to, Time time);
int XGetInputFocus(Display *display, Window *focus_return, int *revert_to_return);
int XQueryPointer(Display *display, Window w, Window *root_return, Window *child_return,
                  int *root_x, int *root_y, int *win_x, int *win_y, unsigned int *mask_return);
int XGrabPointer(Display *display, Window grab_window, Bool owner_events,
                 unsigned int event_mask, int pointer_mode, int keyboard_mode,
                 Window confine_to, Cursor cursor, Time time);
int XUngrabPointer(Display *display, Time time);
int XGrabKeyboard(Display *display, Window grab_window, Bool owner_events,
                  int pointer_mode, int keyboard_mode, Time time);
int XUngrabKeyboard(Display *display, Time time);
int XGrabServer(Display *display);
int XUngrabServer(Display *display);
int XSetCloseDownMode(Display *display, int close_mode);
int XKillClient(Display *display, XID resource);

Atom XInternAtom(Display *display, const char *atom_name, Bool only_if_exists);
char *XGetAtomName(Display *display, Atom atom);
int XInternAtoms(Display *display, char **names, int count, Bool only_if_exists,
                 Atom *atoms_return);
int XChangeProperty(Display *display, Window w, Atom property, Atom type,
                    int format, int mode, const unsigned char *data, int nelements);
int XGetWindowProperty(Display *display, Window w, Atom property,
                       long long_offset, long long_length, Bool del, Atom req_type,
                       Atom *actual_type_return, int *actual_format_return,
                       unsigned long *nitems_return, unsigned long *bytes_after_return,
                       unsigned char **prop_return);
int XDeleteProperty(Display *display, Window w, Atom property);
Atom *XListProperties(Display *display, Window w, int *nprops_return);
int XSetWMProtocols(Display *display, Window w, Atom *protocols, int count);
int XSetWMNormalHints(Display *display, Window w, XSizeHints *hints);
Status XGetWMNormalHints(Display *display, Window w, XSizeHints *hints, long *supplied_return);
char *XResourceManagerString(Display *display);
int XWithdrawWindow(Display *display, Window w, int screen_number);
int XIconifyWindow(Display *display, Window w, int screen_number);
int XSetWMProperties(Display *display, Window w, char *window_name, char *icon_name,
                     char **argv, int argc, XSizeHints *normal_hints, XWMHints *wm_hints,
                     XClassHint *class_hints);
int XSetClassHint(Display *display, Window w, XClassHint *class_hints);
int XSetWMHints(Display *display, Window w, XWMHints *wm_hints);

int XSetSelectionOwner(Display *display, Atom selection, Window owner, Time time);
int XAutoRepeatOn(Display *display);
int XAutoRepeatOff(Display *display);
int XBell(Display *display, int percent);
int XChangeKeyboardControl(Display *display, unsigned long value_mask, XKeyboardControl *values);
int XGetKeyboardControl(Display *display, XKeyboardState *state);

Window XGetSelectionOwner(Display *display, Atom selection);
int XConvertSelection(Display *display, Atom selection, Atom target, Atom property,
                      Window requestor, Time time);
int XSendEvent(Display *display, Window w, Bool propagate, long event_mask, XEvent *event_send);
char *XFetchBytes(Display *display, int *nbytes_return);
int XStoreBytes(Display *display, const char *bytes, int nbytes);
char *XFetchBuffer(Display *display, int *nbytes_return, int buffer);
int XStoreBuffer(Display *display, const char *bytes, int nbytes, int buffer);

GC XCreateGC(Display *display, Drawable d, unsigned long valuemask, XGCValues *values);
int XChangeGC(Display *display, GC gc, unsigned long valuemask, XGCValues *values);
int XCopyGC(Display *display, GC src, unsigned long valuemask, GC dest);
int XFreeGC(Display *display, GC gc);
int XDefineCursor(Display *display, Window w, Cursor cursor);
int XFreeCursor(Display *display, Cursor cursor);
Cursor XCreateFontCursor(Display *display, unsigned int shape);
Cursor XCreatePixmapCursor(Display *display, Pixmap source, Pixmap mask,
                           XColor *foreground, XColor *background,
                           unsigned int xhot, unsigned int yhot);
int XQueryBestCursor(Display *display, Drawable d, unsigned int width,
                     unsigned int height, unsigned int *width_return,
                     unsigned int *height_return);
unsigned long XNextRequest(Display *display);
#define NextRequest(dpy) XNextRequest(dpy)
int XUndefineCursor(Display *display, Window w);
Colormap XCreateColormap(Display *display, Window w, Visual *visual, int alloc);
int XFreeColormap(Display *display, Colormap colormap);
int XSetWindowBackground(Display *display, Window w, unsigned long pixel);
int XSetWindowBorder(Display *display, Window w, unsigned long pixel);
int XSetWindowBorderWidth(Display *display, Window w, unsigned int width);
int XSetWindowBackgroundPixmap(Display *display, Window w, Pixmap pixmap);
int XChangeWindowAttributes(Display *display, Window w, unsigned long valuemask, XSetWindowAttributes *attributes);
int XStoreColors(Display *display, Colormap colormap, XColor *colors, int ncolors);
int XQueryColor(Display *display, Colormap colormap, XColor *def);
int XAllocColorCells(Display *display, Colormap colormap, Bool contig, unsigned long *plane_masks,
                     unsigned int nplanes, unsigned long *pixels, unsigned int ncolors);
XTimeCoord *XGetMotionEvents(Display *display, Window w, Time start, Time stop, int *nevents_return);
int XSetForeground(Display *display, GC gc, unsigned long foreground);
int XSetBackground(Display *display, GC gc, unsigned long background);
int XSetClipRectangles(Display *display, GC gc, int clip_x_origin, int clip_y_origin,
                       XRectangle *rectangles, int n, int ordering);
int XSetClipMask(Display *display, GC gc, Pixmap pixmap);
int XSetLineAttributes(Display *display, GC gc, unsigned int line_width, int line_style,
                       int cap_style, int join_style);
int XFillRectangle(Display *display, Drawable d, GC gc,
                   int x, int y, unsigned int width, unsigned int height);
int XDrawRectangle(Display *display, Drawable d, GC gc,
                   int x, int y, unsigned int width, unsigned int height);
int XDrawLine(Display *display, Drawable d, GC gc,
              int x1, int y1, int x2, int y2);
int XDrawPoint(Display *display, Drawable d, GC gc, int x, int y);
int XDrawSegments(Display *display, Drawable d, GC gc, XSegment *segments, int nsegments);
XFontStruct *XQueryFont(Display *display, XID font_ID);
int XDrawString(Display *display, Drawable d, GC gc,
                int x, int y, const char *string, int length);
int XDrawImageString(Display *display, Drawable d, GC gc,
                     int x, int y, const char *string, int length);
Pixmap XCreatePixmap(Display *display, Drawable d, unsigned int width,
                     unsigned int height, unsigned int depth);
int XFreePixmap(Display *display, Pixmap pixmap);
int XCopyArea(Display *display, Drawable src, Drawable dest, GC gc,
              int src_x, int src_y, unsigned int width, unsigned int height,
              int dest_x, int dest_y);
XImage *XCreateImage(Display *display, Visual *visual, unsigned int depth,
                     int format, int offset, char *data, unsigned int width,
                     unsigned int height, int bitmap_pad, int bytes_per_line);
XImage *XGetImage(Display *display, Drawable d, int x, int y,
                  unsigned int width, unsigned int height,
                  unsigned long plane_mask, int format);
XImage *XSubImage(XImage *image, int x, int y, unsigned int width, unsigned int height);
int XInitImage(XImage *image);
int XDestroyImage(XImage *image);
unsigned long XGetPixel(XImage *image, int x, int y);
int XPutPixel(XImage *image, int x, int y, unsigned long pixel);
int XAddPixel(XImage *image, long value);
int XPutImage(Display *display, Drawable d, GC gc, void *image,
              int src_x, int src_y, int dest_x, int dest_y,
              unsigned int width, unsigned int height);
int XAllocColor(Display *display, Colormap cmap, void *xcolor);
int XAllocNamedColor(Display *display, Colormap cmap, const char *colorname,
                     void *screen_def_return, void *exact_def_return);
int XLookupColor(Display *display, Colormap cmap, const char *colorname,
                 void *exact_def_return, void *screen_def_return);

int XPending(Display *display);
int XNextEvent(Display *display, XEvent *event_return);
Bool XFilterEvent(XEvent *event, Window w);
Bool XCheckIfEvent(Display *display, XEvent *event_return,
                   Bool (*predicate)(Display *, XEvent *, XPointer), XPointer arg);
Bool XIfEvent(Display *display, XEvent *event_return,
              Bool (*predicate)(Display *, XEvent *, XPointer), XPointer arg);
Bool XPeekIfEvent(Display *display, XEvent *event_return,
                  Bool (*predicate)(Display *, XEvent *, XPointer), XPointer arg);
int XConnectionNumber(Display *display);
#define ConnectionNumber(dpy) XConnectionNumber(dpy)
int XPeekEvent(Display *display, XEvent *event_return);
int XFlush(Display *display);
int XSync(Display *display, Bool discard);
Bool XQueryExtension(Display *display, const char *name, int *major_opcode_return,
                     int *first_event_return, int *first_error_return);
char **XListExtensions(Display *display, int *nextensions_return);
KeySym XLookupKeysym(XKeyEvent *key_event, int index);
KeyCode XKeysymToKeycode(Display *display, KeySym keysym);
KeySym XStringToKeysym(const char *string);
int XLookupString(XKeyEvent *event_struct, char *buffer_return,
                  int bytes_buffer, KeySym *keysym_return, void *status_in_out);
int XFree(void *data);
int XFreeFontInfo(char **names, XFontStruct *free_info, int n_fonts);
void *Xmalloc(size_t size);
void *Xcalloc(size_t nmemb, size_t size);
void *Xrealloc(void *ptr, size_t size);
int Xfree(void *data);
char *XDisplayName(const char *display);
const char *XKeysymToString(KeySym keysym);
int XSetFont(Display *display, GC gc, Font font);
int XGetGCValues(Display *display, GC gc, unsigned long valuemask, XGCValues *values_return);
int XFillRectangles(Display *display, Drawable d, GC gc, XRectangle *rectangles, int nrectangles);
int XInstallColormap(Display *display, Colormap colormap);
int XUninstallColormap(Display *display, Colormap colormap);
XFontStruct *XLoadQueryFont(Display *display, const char *name);
int XUnloadFont(Display *display, Font font);
int XAddToSaveSet(Display *display, Window w);
int XRemoveFromSaveSet(Display *display, Window w);
int XAllowEvents(Display *display, int event_mode, Time time);
int XChangeActivePointerGrab(Display *display, unsigned int event_mask, Cursor cursor, Time time);
int XGrabButton(Display *display, unsigned int button, unsigned int modifiers,
                Window grab_window, Bool owner_events, unsigned int event_mask,
                int pointer_mode, int keyboard_mode, Window confine_to, Cursor cursor);
int XUngrabButton(Display *display, unsigned int button, unsigned int modifiers, Window grab_window);
int XWindowEvent(Display *display, Window w, long event_mask, XEvent *event_return);
Bool XCheckWindowEvent(Display *display, Window w, long event_mask, XEvent *event_return);
int XPutBackEvent(Display *display, XEvent *event);


typedef struct {
    int max_keypermod;
    KeyCode *modifiermap;
} XModifierKeymap;

int XGrabKey(Display *display, int keycode, unsigned int modifiers, Window grab_window,
             Bool owner_events, int pointer_mode, int keyboard_mode);
int XUngrabKey(Display *display, int keycode, unsigned int modifiers, Window grab_window);
void *XSetIOErrorHandler(void *handler);
XModifierKeymap *XGetModifierMapping(Display *display);
int XFreeModifiermap(XModifierKeymap *modmap);
int XDisplayKeycodes(Display *display, int *min_keycodes_return, int *max_keycodes_return);
KeySym *XGetKeyboardMapping(Display *display, KeyCode first_keycode, int keycode_count,
                            int *keysyms_per_keycode_return);
#define DefaultRootWindow(dpy) RootWindow(dpy, DefaultScreen(dpy))
#define DefaultVisual(dpy, scr) XDefaultVisual(dpy, scr)
#define DefaultDepth(dpy, scr) XDefaultDepth(dpy, scr)
#define DefaultVisualOfScreen(s) ((s)->root_visual)
#define DefaultDepthOfScreen(s) ((s)->root_depth)
Bool XGetEventData(Display *display, XGenericEventCookie *cookie);
void XFreeEventData(Display *display, XGenericEventCookie *cookie);

#define VisualScreenMask (1L << 1)
#define AllocNone 0
#define AllocAll 1
#define VisibilityUnobscured 0
#define VisibilityPartiallyObscured 1
#define VisibilityFullyObscured 2
#define WidthMMOfScreen(s) ((s)->mm_width)
#define HeightMMOfScreen(s) ((s)->mm_height)
XVisualInfo *XGetVisualInfo(Display *display, long vinfo_mask, XVisualInfo *vinfo_template, int *nitems_return);
Visual *XDefaultVisual(Display *display, int screen_number);
int XDefaultDepth(Display *display, int screen_number);

void XRefreshKeyboardMapping(XMappingEvent *event_map);
Bool XSynchronize(Display *display, Bool onoff);
XClassHint *XAllocClassHint(void);
void XFreeClassHint(XClassHint *class_hints);
Status XmbSetWMProperties(Display *display, Window w, const char *window_name,
                          const char *icon_name, char **argv, int argc,
                          XSizeHints *normal_hints, XWMHints *wm_hints,
                          XClassHint *class_hints);
void XProcessInternalConnection(Display *display, int fd);
int XBell(Display *display, int percent);

typedef struct {
    unsigned char *value;
    Atom encoding;
    int format;
    unsigned long nitems;
} XTextProperty;

int XGetErrorText(Display *display, int code, char *buffer_return, int length);
unsigned long XLastKnownRequestProcessed(Display *display);
Status XGetTextProperty(Display *display, Window window, XTextProperty *text_prop,
                        Atom property);
Status XSetTextProperty(Display *display, Window window, XTextProperty *text_prop,
                        Atom property);
Status XmbTextPropertyToTextList(Display *display, const XTextProperty *text_prop,
                                 char ***list_return, int *count_return);
Status Xutf8TextPropertyToTextList(Display *display, const XTextProperty *text_prop,
                                   char ***list_return, int *count_return);
Status XStringListToTextProperty(char **list, int count, XTextProperty *text_prop_return);
void XFreeStringList(char **list);

#define DisplayWidth(dpy, scr) XDisplayWidth(dpy, scr)
#define DisplayHeight(dpy, scr) XDisplayHeight(dpy, scr)
#define DisplayWidthMM(dpy, scr) XDisplayWidthMM(dpy, scr)
#define DisplayHeightMM(dpy, scr) XDisplayHeightMM(dpy, scr)
#define XCompoundTextStyle 3
VisualID XVisualIDFromVisual(Visual *visual);
Status XmbTextListToTextProperty(Display *display, char **list, int count,
                                 int style, XTextProperty *text_prop_return);
int XDisplayWidthMM(Display *display, int screen_number);
int XDisplayHeightMM(Display *display, int screen_number);

/* Standard X11 constants and types used by GTK 3's X11 backend. */
#ifndef CurrentTime
#define CurrentTime 0L
#endif
#define None 0L
#define ParentRelative 1L
#define CopyFromParent 0L
#define PointerWindow 0L
#define InputFocus 1L
#define PointerRoot 1L
#define AnyPropertyType 0L
#define AnyKey 0L
#define AnyButton 0L
#define AllTemporary 0L
#define IsUnmapped 0
#define IsUnviewable 1
#define IsViewable 2
#define ForgetGravity 0
#define NorthWestGravity 1
#define NorthGravity 2
#define NorthEastGravity 3
#define WestGravity 4
#define CenterGravity 5
#define EastGravity 6
#define SouthWestGravity 7
#define SouthGravity 8
#define SouthEastGravity 9
#define StaticGravity 10
#define UnmapGravity 0
#define BlackPixel(dpy, scr) XBlackPixel(dpy, scr)
#define WhitePixel(dpy, scr) XWhitePixel(dpy, scr)

#define InputHint (1L << 0)
#define StateHint (1L << 1)
#define IconPixmapHint (1L << 2)
#define IconWindowHint (1L << 3)
#define IconPositionHint (1L << 4)
#define IconMaskHint (1L << 5)
#define WindowGroupHint (1L << 6)
#define AllHints (InputHint|StateHint|IconPixmapHint|IconWindowHint|IconPositionHint|IconMaskHint|WindowGroupHint)
#define XUrgencyHint (1L << 8)
#define WithdrawnState 0
#define NormalState 1
#define IconicState 3

typedef struct {
    int x, y;
    int width, height;
    int border_width;
    Window sibling;
    int stack_mode;
} XWindowChanges;

XSizeHints *XAllocSizeHints(void);
XClassHint *XAllocClassHint(void);
int XSetTransientForHint(Display *display, Window w, Window prop_window);
int XParseGeometry(const char *string, int *x_return, int *y_return,
                   unsigned int *width_return, unsigned int *height_return);
int XRestackWindows(Display *display, Window *windows, int nwindows);
int XReconfigureWMWindow(Display *display, Window w, int screen_number,
                         unsigned int value_mask, XWindowChanges *changes);
#endif
