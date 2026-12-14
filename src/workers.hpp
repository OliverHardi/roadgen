#pragma once
// Tiny thread pool. Generation functions are pure, so workers only need the
// inputs by value; results come back through the app's own mailbox.
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace rg {

class Workers {
public:
    explicit Workers(unsigned n) {
        for (unsigned i = 0; i < n; ++i) threads_.emplace_back([this] { loop(); });
    }
    ~Workers() { shutdown(); }

    void submit(std::function<void()> fn) {
        {
            std::lock_guard lk(m_);
            q_.push_back(std::move(fn));
        }
        cv_.notify_one();
    }
    void shutdown() {
        {
            std::lock_guard lk(m_);
            stop_ = true;
            q_.clear();
        }
        cv_.notify_all();
        for (auto& t : threads_)
            if (t.joinable()) t.join();
        threads_.clear();
    }
    unsigned size() const { return (unsigned)threads_.size(); }

private:
    void loop() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock lk(m_);
                cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
                if (stop_) return;
                fn = std::move(q_.front());
                q_.pop_front();
            }
            fn();
        }
    }

    std::vector<std::thread> threads_;
    std::deque<std::function<void()>> q_;
    std::mutex m_;
    std::condition_variable cv_;
    bool stop_ = false;
};

}  // namespace rg
