/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_EXTENSIONS_XSHM_H
#define _TRUEUNIX_X11_EXTENSIONS_XSHM_H
#include <X11/Xlib.h>
typedef struct {
    int shmid;
    char *shmaddr;
    Bool readOnly;
    unsigned long size;
    unsigned long completion_event;
} XShmSegmentInfo;
Bool XShmQueryExtension(Display *display);
int XShmGetImage(Display *display, Drawable d, XImage *image, int x, int y,
                 unsigned long plane_mask);
int XShmPutImage(Display *display, Drawable d, GC gc, XImage *image,
                 int src_x, int src_y, int dst_x, int dst_y,
                 unsigned int width, unsigned int height, Bool send_event);
#endif
