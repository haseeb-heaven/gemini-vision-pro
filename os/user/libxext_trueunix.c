/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Minimal X11 extension client library for the ReUnix X server.
 * The Sync extension is not implemented by the ReUnix X server, so query
 * entry points report it absent and alarm/counter requests fail; the
 * client-side XSyncValue helpers are complete.
 */
#include <X11/Xlib.h>
#include <X11/extensions/sync.h>
#include <string.h>

void XSyncIntToValue(XSyncValue *value_return, int int_value)
{
    value_return->hi = int_value < 0 ? -1 : 0;
    value_return->lo = (unsigned int)int_value;
}

void XSyncIntsToValue(XSyncValue *value_return, unsigned int low, int high)
{
    value_return->lo = low;
    value_return->hi = high;
}

unsigned int XSyncValueLow32(XSyncValue v)
{
    return v.lo;
}

int XSyncValueHigh32(XSyncValue v)
{
    return v.hi;
}

Bool XSyncValueGreaterThan(XSyncValue a, XSyncValue b)
{
    return a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo);
}

Bool XSyncValueLessThan(XSyncValue a, XSyncValue b)
{
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

Bool XSyncValueGreaterOrEqual(XSyncValue a, XSyncValue b)
{
    return !XSyncValueLessThan(a, b);
}

Bool XSyncValueLessOrEqual(XSyncValue a, XSyncValue b)
{
    return !XSyncValueGreaterThan(a, b);
}

Bool XSyncValueEqual(XSyncValue a, XSyncValue b)
{
    return a.hi == b.hi && a.lo == b.lo;
}

Bool XSyncValueIsNegative(XSyncValue value)
{
    return value.hi < 0;
}

Bool XSyncValueIsZero(XSyncValue value)
{
    return value.hi == 0 && value.lo == 0;
}

Bool XSyncValueIsPositive(XSyncValue value)
{
    return value.hi >= 0 && !XSyncValueIsZero(value);
}

void XSyncValueAdd(XSyncValue *result, XSyncValue a, XSyncValue b, Bool *overflow)
{
    unsigned long long sum = ((unsigned long long)(unsigned int)a.hi << 32) | a.lo;
    sum += ((unsigned long long)(unsigned int)b.hi << 32) | b.lo;
    result->lo = (unsigned int)sum;
    result->hi = (int)(sum >> 32);
    if (overflow != NULL)
        *overflow = ((a.hi < 0) == (b.hi < 0)) && ((result->hi < 0) != (a.hi < 0));
}

void XSyncValueSubtract(XSyncValue *result, XSyncValue a, XSyncValue b, Bool *overflow)
{
    unsigned long long av = ((unsigned long long)(unsigned int)a.hi << 32) | a.lo;
    unsigned long long bv = ((unsigned long long)(unsigned int)b.hi << 32) | b.lo;
    av -= bv;
    result->lo = (unsigned int)av;
    result->hi = (int)(av >> 32);
    if (overflow != NULL)
        *overflow = False;
}

void XSyncMaxValue(XSyncValue *value)
{
    value->hi = 2147483647;
    value->lo = 0xffffffffU;
}

void XSyncMinValue(XSyncValue *value)
{
    value->hi = -1;
    value->lo = 0xffffffffU;
}

Status XSyncQueryExtension(Display *dpy, int *event_base_return, int *error_base_return)
{
    (void)dpy;
    if (event_base_return != NULL)
        *event_base_return = 0;
    if (error_base_return != NULL)
        *error_base_return = 0;
    return 0;
}

Status XSyncInitialize(Display *dpy, int *major, int *minor)
{
    (void)dpy;
    if (major != NULL)
        *major = 0;
    if (minor != NULL)
        *minor = 0;
    return 0;
}

XSyncSystemCounter *XSyncListSystemCounters(Display *dpy, int *n)
{
    (void)dpy;
    if (n != NULL)
        *n = 0;
    return NULL;
}

void XSyncFreeSystemCounterList(XSyncSystemCounter *list)
{
    (void)list;
}

XSyncCounter XSyncCreateCounter(Display *dpy, XSyncValue initial_value)
{
    (void)dpy;
    (void)initial_value;
    return None;
}

Status XSyncSetCounter(Display *dpy, XSyncCounter counter, XSyncValue value)
{
    (void)dpy;
    (void)counter;
    (void)value;
    return 0;
}

Status XSyncChangeCounter(Display *dpy, XSyncCounter counter, XSyncValue value)
{
    (void)dpy;
    (void)counter;
    (void)value;
    return 0;
}

Status XSyncDestroyCounter(Display *dpy, XSyncCounter counter)
{
    (void)dpy;
    (void)counter;
    return 0;
}

Status XSyncQueryCounter(Display *dpy, XSyncCounter counter, XSyncValue *value)
{
    (void)dpy;
    (void)counter;
    if (value != NULL)
        memset(value, 0, sizeof(*value));
    return 0;
}

Status XSyncAwait(Display *dpy, XSyncWaitCondition *list, int n)
{
    (void)dpy;
    (void)list;
    (void)n;
    return 0;
}

XSyncAlarm XSyncCreateAlarm(Display *dpy, unsigned long mask, XSyncAlarmAttributes *values)
{
    (void)dpy;
    (void)mask;
    (void)values;
    return None;
}

Status XSyncDestroyAlarm(Display *dpy, XSyncAlarm alarm)
{
    (void)dpy;
    (void)alarm;
    return 0;
}

Status XSyncQueryAlarm(Display *dpy, XSyncAlarm alarm, XSyncAlarmAttributes *values)
{
    (void)dpy;
    (void)alarm;
    if (values != NULL)
        memset(values, 0, sizeof(*values));
    return 0;
}

Status XSyncChangeAlarm(Display *dpy, XSyncAlarm alarm, unsigned long mask, XSyncAlarmAttributes *values)
{
    (void)dpy;
    (void)alarm;
    (void)mask;
    (void)values;
    return 0;
}

Status XSyncSetPriority(Display *dpy, XID resource, int priority)
{
    (void)dpy;
    (void)resource;
    (void)priority;
    return 0;
}

Status XSyncGetPriority(Display *dpy, XID resource, int *priority)
{
    (void)dpy;
    (void)resource;
    if (priority != NULL)
        *priority = 0;
    return 0;
}

XSyncFence XSyncCreateFence(Display *dpy, Drawable d, Bool initially_triggered)
{
    (void)dpy;
    (void)d;
    (void)initially_triggered;
    return None;
}

Bool XSyncTriggerFence(Display *dpy, XSyncFence fence)
{
    (void)dpy;
    (void)fence;
    return False;
}

Bool XSyncResetFence(Display *dpy, XSyncFence fence)
{
    (void)dpy;
    (void)fence;
    return False;
}

Bool XSyncDestroyFence(Display *dpy, XSyncFence fence)
{
    (void)dpy;
    (void)fence;
    return False;
}

Bool XSyncQueryFence(Display *dpy, XSyncFence fence, Bool *triggered)
{
    (void)dpy;
    (void)fence;
    if (triggered != NULL)
        *triggered = False;
    return False;
}

Bool XSyncAwaitFence(Display *dpy, const XSyncFence *fence_list, int n_fences)
{
    (void)dpy;
    (void)fence_list;
    (void)n_fences;
    return False;
}
