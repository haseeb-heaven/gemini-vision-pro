/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_XLIB_H
#define _TRUEUNIX_X11_XLIB_H

#include <X11/X.h>
#include <stddef.h>

typedef struct _XDisplay Display;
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
    int x, y;
    int width, height;
    int count;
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

typedef union _XEvent {
    int type;
    XAnyEvent xany;
    XKeyEvent xkey;
    XButtonEvent xbutton;
    XMotionEvent xmotion;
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
    VisualID visual;
    Window root;
    int c_class;
    int map_state;
    int override_redirect;
    long your_event_mask;
    long all_event_masks;
    Colormap colormap;
} XWindowAttributes;

typedef struct {
    int x, y;
    int width, height;
    int min_width, min_height;
    int max_width, max_height;
    int width_inc, height_inc;
    int min_aspect_x, min_aspect_y;
    int max_aspect_x, max_aspect_y;
    int base_width, base_height;
    int win_gravity;
} XSizeHints;

typedef struct {
    Visual *visual;
    VisualID visualid;
    int screen;
    int depth;
    int c_class;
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

typedef struct {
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
} Screen;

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
void *XSetErrorHandler(void *handler);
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
int XListProperties(Display *display, Window w, int *nprops_return);
int XSetWMProtocols(Display *display, Window w, Atom *protocols, int count);
int XSetWMNormalHints(Display *display, Window w, XSizeHints *hints);

int XSetSelectionOwner(Display *display, Atom selection, Window owner, Time time);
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

#endif
