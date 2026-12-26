import { useLayoutEffect, useRef, useState } from 'react'

// 캔버스가 차지할 실제 영역을 잰다. key가 바뀌면 대상 요소를 다시 찾는다.
export function useElementSize(key) {
  // 캔버스 크기는 컨테이너를 실측한다. 예전엔 window.innerWidth에서 상수를 뺀
  // 값이라 실제 여백과 어긋났고(가로는 남고 세로는 넘침), 창 크기를 바꿔도
  // 갱신되지 않았다.
  const host = useRef(null)
  const [size, setSize] = useState({ w: 900, h: 640 })
  // 캔버스 컨테이너 크기 추적 — 창 조절·패널 접기에도 캔버스가 따라간다
  useLayoutEffect(() => {
    const el = host.current
    if (!el) return
    // 첫 프레임에도 실제 호스트 크기를 쓴다. ResizeObserver의 첫 통지는 그보다 늦을 수 있다.
    const measure = () => {
      const w = el.clientWidth, h = el.clientHeight
      if (w && h) setSize(old => old.w === w && old.h === h ? old : { w, h })
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [key])

  return [host, size]
}
