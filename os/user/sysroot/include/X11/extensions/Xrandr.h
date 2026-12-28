/* ReUnix project code; not part of original Research Unix V7.
 * RandR extension client API (1.0 screen configuration + 1.2 CRTC subset). */
#ifndef _TRUEUNIX_X11_EXTENSIONS_XRANDR_H
#define _TRUEUNIX_X11_EXTENSIONS_XRANDR_H

#include <X11/Xlib.h>

typedef XID RROutput;
typedef XID RRCrtc;
typedef XID RRMode;
typedef uint16_t Rotation;

#define RR_Rotate_0  1
#define RR_Rotate_90 2
#define RR_Rotate_180 4
#define RR_Rotate_270 8

typedef unsigned short SizeID;
typedef unsigned short SubpixelOrder;

typedef struct {
    int width;
    int height;
    int mwidth;
    int mheight;
} XRRScreenSize;

struct _XRRScreenConfiguration {
    Display *dpy;
    Window root;
    int nSizes;
    XRRScreenSize *sizes;
    SizeID current_size;
    Rotation rotation;
    int rate;
};

struct _XRRModeInfo {
    RRMode id;
    unsigned int width;
    unsigned int height;
    unsigned long dotClock;
    unsigned int hSyncStart;
    unsigned int hSyncEnd;
    unsigned int hTotal;
    unsigned int hSkew;
    unsigned int vSyncStart;
    unsigned int vSyncEnd;
    unsigned int vTotal;
    char *name;
    unsigned int nameLength;
    unsigned long modeFlags;
};

typedef struct {
    Time timestamp;
    int x;
    int y;
    unsigned int width;
    unsigned int height;
    RRMode mode;
    Rotation rotation;
    int noutput;
    RROutput *outputs;
    Rotation rotations;
    int npossible;
    RROutput *possible;
} XRRCrtcInfo;

typedef struct {
    Time timestamp;
    Time configTimestamp;
    int ncrtc;
    RRCrtc *crtcs;
    int noutput;
    RROutput *outputs;
    int nmode;
    XRRModeInfo *modes;
} XRRScreenResources;

typedef struct {
    int size;
    unsigned short *red;
    unsigned short *green;
    unsigned short *blue;
} XRRCrtcGamma;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    Window root;
    Time timestamp;
    Time config_timestamp;
    SizeID size_index;
    SubpixelOrder subpixel_order;
    Rotation rotation;
    int width;
    int height;
    int mwidth;
    int mheight;
} XRRScreenChangeNotifyEvent;

typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Window window;
    int subtype;
} XRRNotifyEvent;

Bool XRRQueryExtension(Display *display, int *event_base_return, int *error_base_return);
Status XRRQueryVersion(Display *display, int *major_version_return, int *minor_version_return);

XRRScreenConfiguration *XRRGetScreenInfo(Display *display, Window window);
XRRScreenSize *XRRConfigSizes(XRRScreenConfiguration *config, int *nSizes);
SizeID XRRConfigCurrentConfiguration(XRRScreenConfiguration *config, Rotation *rotation);
int XRRConfigCurrentRate(XRRScreenConfiguration *config);
void XRRFreeScreenConfigInfo(XRRScreenConfiguration *config);
Status XRRSetScreenConfig(Display *display, XRRScreenConfiguration *config, Drawable draw,
                          int size_index, Rotation rotation, Time timestamp);
Status XRRSetScreenConfigAndRate(Display *display, XRRScreenConfiguration *config,
                                 Drawable draw, int size_index, Rotation rotation,
                                 int rate, Time timestamp);
XRRScreenSize *XRRSizes(Display *display, int screen_number, int *nsizes);

XRRScreenResources *XRRGetScreenResources(Display *display, Window window);
XRRScreenResources *XRRGetScreenResourcesCurrent(Display *display, Window window);
void XRRFreeScreenResources(XRRScreenResources *resources);
XRRCrtcInfo *XRRGetCrtcInfo(Display *display, XRRScreenResources *resources, RRCrtc crtc);
void XRRFreeCrtcInfo(XRRCrtcInfo *crtc_info);
Status XRRSetCrtcConfig(Display *display, XRRScreenResources *resources, RRCrtc crtc,
                        Time timestamp, int x, int y, RRMode mode, Rotation rotation,
                        RROutput *outputs, int noutputs);


#define RRSetConfigSuccess 0
#define RRSetConfigInvalidConfigTime 1
#define RRSetConfigInvalidTime 2
#define RRSetConfigFailed 3
#define RR_Reflect_X 1
#define RR_Reflect_Y 2

#define RRScreenChangeNotify 0
#define RRNotify 1
#define RRNumberEvents 2
#define RRScreenChangeNotifyMask (1L << 0)
#define RRCrtcChangeNotifyMask (1L << 1)
#define RROutputChangeNotifyMask (1L << 2)
#define RROutputPropertyNotifyMask (1L << 3)
#define RR_Connected 0
#define RR_Disconnected 1
#define RR_UnknownConnection 2

typedef struct {
    Time timestamp;
    RRCrtc crtc;
    char *name;
    int nameLen;
    unsigned long mm_width;
    unsigned long mm_height;
    unsigned char connection;
    SubpixelOrder subpixel_order;
    int ncrtc;
    RRCrtc *crtcs;
    int nclone;
    RRCrtc *clones;
    int nmode;
    int npreferred;
    RRMode *modes;
} XRROutputInfo;

typedef struct {
    Atom name;
    Bool primary;
    Bool automatic;
    int noutput;
    int x, y, width, height;
    int mwidth, mheight;
    RROutput *outputs;
} XRRMonitorInfo;

XRRMonitorInfo *XRRGetMonitors(Display *display, Window window, Bool get_active, int *nmonitors);
void XRRFreeMonitors(XRRMonitorInfo *monitors);
XRROutputInfo *XRRGetOutputInfo(Display *display, XRRScreenResources *resources, RROutput output);
void XRRFreeOutputInfo(XRROutputInfo *output_info);
RROutput XRRGetOutputPrimary(Display *display, Window window);

#define RR_PROPERTY_RANDR_EDID "EDID"
Status XRRGetOutputProperty(Display *display, RROutput output, Atom property,
                            long offset, long length, Bool _delete, Bool pending,
                            Atom req_type, Atom *actual_type_return,
                            int *actual_format_return, unsigned long *nitems_return,
                            unsigned long *bytes_after_return,
                            unsigned char **prop_return);
void XRRSelectInput(Display *display, Window window, int mask);
Bool XRRUpdateConfiguration(XEvent *event);
Status XRRGetScreenSizeRange(Display *display, Window window, int *minWidth, int *minHeight,
                             int *maxWidth, int *maxHeight);
void XRRSetScreenSize(Display *display, Window window, int width, int height,
                      int mmWidth, int mmHeight);
void XRRSetOutputPrimary(Display *display, Window window, RROutput output);
XRRCrtcGamma *XRRAllocGamma(int size);
void XRRFreeGamma(XRRCrtcGamma *gamma);
int XRRGetCrtcGammaSize(Display *display, RRCrtc crtc);
XRRCrtcGamma *XRRGetCrtcGamma(Display *display, RRCrtc crtc);
void XRRSetCrtcGamma(Display *display, RRCrtc crtc, XRRCrtcGamma *gamma);
#endif
