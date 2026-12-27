/* ReUnix project code; X Synchronization extension client stubs. */
#ifndef _TRUEUNIX_X11_EXTENSIONS_SYNC_H
#define _TRUEUNIX_X11_EXTENSIONS_SYNC_H
#include <X11/Xlib.h>

typedef XID XSyncCounter;
typedef XID XSyncAlarm;
typedef struct { int hi; unsigned int lo; } XSyncValue;

#define XSyncValueHigh32(v) ((v).hi)
#define XSyncValueLow32(v) ((v).lo)
#define XSyncMaxValue ((XSyncValue){2147483647, 0xffffffffU})

Bool XSyncQueryExtension(Display *display, int *event_base_return, int *error_base_return);
Status XSyncInitialize(Display *display, int *major_version_return, int *minor_version_return);
XSyncCounter XSyncCreateCounter(Display *display, XSyncValue initial_value);
Bool XSyncDestroyCounter(Display *display, XSyncCounter counter);
Bool XSyncSetCounter(Display *display, XSyncCounter counter, XSyncValue value);
void XSyncIntToValue(XSyncValue *value_return, int int_value);
void XSyncIntsToValue(XSyncValue *value_return, unsigned int low, int high);
Bool XSyncValueIsZero(XSyncValue value);
#endif
