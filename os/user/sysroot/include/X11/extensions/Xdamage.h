/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_EXTENSIONS_XDAMAGE_H
#define _TRUEUNIX_X11_EXTENSIONS_XDAMAGE_H
#include <X11/Xlib.h>
typedef XID Damage;
#define XDamageNumberEvents 2
#define XDamageReportRawRectangles 0
#define XDamageReportDeltaRectangles 1
#define XDamageReportBoundingBox 2
#define XDamageReportNonEmpty 3
#define XDamageNotify 0
typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    Drawable drawable;
    Damage damage;
    int level;
    Bool more;
    Time timestamp;
    XRectangle area;
    XRectangle geometry;
} XDamageNotifyEvent;
Bool XDamageQueryExtension(Display *display, int *event_base, int *error_base);
Damage XDamageCreate(Display *display, Drawable drawable, int level);
void XDamageDestroy(Display *display, Damage damage);
void XDamageSubtract(Display *display, Damage damage, XID repair, XID parts);
#endif
