#pragma once
#include <cstdint>

namespace at {

// Warmup lineaire puis decroissance cosinus jusqu'a min_lr.
class Scheduler {
public:
    Scheduler(float max_lr, float min_lr, int64_t warmup_steps, int64_t total_steps);
    float lr_at(int64_t step) const;  // step commence a 0

private:
    float max_lr_, min_lr_;
    int64_t warmup_, total_;
};

}  // namespace at