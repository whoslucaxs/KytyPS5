#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace Common {

class ScopedPipelineCompilation {
public:
	static bool Enabled() {
		static const bool enabled = [] {
			const char* value = std::getenv("KYTY_GTAVI_PIPELINE_WAIT");
			return value != nullptr && std::string_view(value) == "1";
		}();
		return enabled;
	}

	static bool Active() { return s_active.load() != 0; }
	static uint64_t SlowCompletions() { return s_slow_completions.load(); }

	ScopedPipelineCompilation() {
		if (Enabled()) {
			m_started = Clock::now();
			s_active.fetch_add(1);
		}
	}

	~ScopedPipelineCompilation() {
		if (Enabled()) {
			if (Clock::now() - m_started >= std::chrono::milliseconds(500)) {
				s_slow_completions.fetch_add(1);
			}
			s_active.fetch_sub(1);
		}
	}

	ScopedPipelineCompilation(const ScopedPipelineCompilation&) = delete;
	ScopedPipelineCompilation& operator=(const ScopedPipelineCompilation&) = delete;

private:
	using Clock = std::chrono::steady_clock;
	inline static std::atomic<unsigned> s_active {0};
	inline static std::atomic<uint64_t> s_slow_completions {0};
	Clock::time_point m_started {};
};

} // namespace Common
