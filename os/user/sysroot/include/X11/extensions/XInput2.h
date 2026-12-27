/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_EXTENSIONS_XINPUT2_H
#define _TRUEUNIX_X11_EXTENSIONS_XINPUT2_H
#include <X11/Xlib.h>
typedef int XIAllDevices;
typedef int XIAllMasterDevices;
typedef int XIDeviceId;
typedef int XITouchId;
typedef struct {
    int deviceid;
    int use;
    int attachment;
    int enabled;
    int num_classes;
    void **classes;
} XIDeviceInfo;
typedef struct {
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    int extension;
    int evtype;
    Time time;
    int deviceid;
    int sourceid;
    int detail;
    Window root;
    Window event;
    Window child;
    void *buttons;
    void *valuators;
    void *mods;
} XIEvent;
typedef struct {
    int deviceid;
    int mask_len;
    unsigned char *mask;
} XIEventMask;
Bool XIQueryExtension(Display *display, int *opcode, int *event, int *error);
int XIQueryVersion(Display *display, int *major_inout, int *minor_inout);
XIDeviceInfo *XIQueryDevice(Display *display, int deviceid, int *ndevices_return);
void XIFreeDeviceInfo(XIDeviceInfo *info);
void XISelectEvents(Display *display, Window win, XIEventMask *masks, int num_masks);
void XIGrabButton(Display *display, int deviceid, int button, Window grab_window,
                  Cursor cursor, int grab_mode, int paired_device_mode,
                  Bool owner_events, XIEventMask *mask, int num_masks, unsigned int modifiers);
void XIUngrabButton(Display *display, int deviceid, int button, Window grab_window,
                    unsigned int modifiers);
void XIGrabEnter(Display *display, int deviceid, Window grab_window, Cursor cursor,
                 int grab_mode, int paired_device_mode, Bool owner_events,
                 XIEventMask *mask, int num_masks, Time time);
void XIGrabFocusIn(Display *display, int deviceid, Window grab_window,
                   int grab_mode, int paired_device_mode, Bool owner_events,
                   XIEventMask *mask, int num_masks, Time time);
void XIUngrabFocusIn(Display *display, int deviceid, Window grab_window, Time time);
void XISetMask(unsigned char *ptr, int event);
Bool XIQueryPointer(Display *display, int deviceid, Window win, Window *root_return,
                    Window *child_return, double *root_x, double *root_y,
                    double *win_x, double *win_y, void *mods_return, void *buttons_return);
#endif
