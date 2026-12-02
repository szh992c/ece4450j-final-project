"""兼容入口；实际实现保留在原模块。"""
import runpy

if __name__ == "__main__":
    runpy.run_module("scripts.inspect_round14_slow_requests", run_name="__main__")
