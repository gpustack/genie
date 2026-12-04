#include <os/log.h>
#include <stdint.h>

os_log_t genie_os_log_create(const char *subsystem, const char *category) {
    return os_log_create(subsystem, category);
}

void genie_os_log_emit(os_log_t log, uint8_t level, const char *message) {
    switch (level) {
        case 16:
            os_log_error(log, "%{public}s", message);
            break;
        case 17:
            os_log_fault(log, "%{public}s", message);
            break;
        case 1:
            os_log_info(log, "%{public}s", message);
            break;
        case 2:
            os_log_debug(log, "%{public}s", message);
            break;
        default:
            os_log(log, "%{public}s", message);
            break;
    }
}
