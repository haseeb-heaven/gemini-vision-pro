/* ReUnix project code; not part of original Research Unix V7. */
/* Out-of-line std::__shared_weak_count helpers normally provided by the
 * libc++ runtime library, for the cross-built upstream vte-2.91 on S4. */
#include <__memory/shared_count.h>

namespace std {
inline namespace __1 {

__shared_count::~__shared_count() {}

__shared_weak_count::~__shared_weak_count() {}

void __shared_weak_count::__release_weak() noexcept
{
    if (--__shared_weak_owners_ == -1)
        __on_zero_shared_weak();
}

__shared_weak_count* __shared_weak_count::lock() noexcept
{
    long owners = __shared_owners_ + 1;
    if (owners == 0)
        return nullptr;
    __shared_owners_ = owners;
    return this;
}

const void* __shared_weak_count::__get_deleter(const type_info&) const noexcept
{
    return nullptr;
}

} }
