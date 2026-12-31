// 1046. 最后一块石头的重量
pub mod n1046 {
    pub fn last_stone_weight(stones: Vec<i32>) -> i32 {
        let mut heap = std::collections::BinaryHeap::from(stones);
        while heap.len() > 1 {
            let x = heap.pop().unwrap();
            let y = heap.pop().unwrap();
            if x != y {
                heap.push(x - y);
            }
        }
        heap.pop().unwrap_or(0)
    }
}

// 3264. K 次乘运算后的最终数组 I
pub mod n3264 {
    pub fn get_final_state(nums: Vec<i32>, k: i32, multiplier: i32) -> Vec<i32> {
        // Reverse 实现最小堆，元组 (value, index)
        let mut pq = std::collections::BinaryHeap::new();
        let mut arr = nums;
        for (idx, &val) in arr.iter().enumerate() {
            pq.push(std::cmp::Reverse((val, idx)));
        }

        for _ in 0..k {
            let std::cmp::Reverse((_, i)) = pq.pop().unwrap();
            arr[i] *= multiplier;
            pq.push(std::cmp::Reverse((arr[i], i)));
        }
        arr
    }
}

// 2558. 从数量最多的堆取走礼物
pub mod n2558 {
    pub fn pick_gifts(gifts: Vec<i32>, k: i32) -> i64 {
        let mut h = std::collections::BinaryHeap::from(gifts);
        for _ in 0..k {
            let top = h.pop().unwrap();
            h.push((top as f64).sqrt() as i32);
            if *h.peek().unwrap() == 1 {
                break;
            }
        }
        h.iter().map(|&x| x as i64).sum()
    }
}

// 2336. 无限集中的最小数字
pub mod n2336 {
    use std::collections::BTreeSet;

    pub struct SmallestInfiniteSet {
        pub thres: i32,
        pub s: BTreeSet<i32>,
    }

    impl Default for SmallestInfiniteSet {
        fn default() -> Self {
            Self::new()
        }
    }

    impl SmallestInfiniteSet {
        pub fn new() -> Self {
            Self {
                thres: 1,
                s: BTreeSet::new(),
            }
        }

        pub fn pop_smallest(&mut self) -> i32 {
            if self.s.is_empty() {
                let ans = self.thres;
                self.thres += 1;
                ans
            } else {
                let &val = self.s.iter().next().unwrap();
                self.s.remove(&val);
                val
            }
        }

        pub fn add_back(&mut self, num: i32) {
            if num < self.thres {
                self.s.insert(num);
            }
        }
    }
}

// 2530. 执行 K 次操作后的最大分数
pub mod n2530 {
    pub fn max_kelements(nums: Vec<i32>, k: i32) -> i64 {
        let mut h = std::collections::BinaryHeap::from(nums);

        let mut ans = 0i64;

        for _ in 0..k {
            let mx = h.pop().unwrap();

            ans += mx as i64;

            h.push((mx + 2) / 3);
        }

        ans
    }
}

// 3066. 超过阈值的最少操作数 II
pub mod n3066 {
    pub fn min_operations(nums: Vec<i32>, k: i32) -> i32 {
        let mut h = std::collections::BinaryHeap::new();
        for x in nums {
            h.push(std::cmp::Reverse(x as i64));
        }

        let mut ans = 0;
        while h.len() > 1
            && let Some(std::cmp::Reverse(x)) = h.peek()
            && *x < k as i64
        {
            let std::cmp::Reverse(x) = h.pop().unwrap();
            let std::cmp::Reverse(y) = h.pop().unwrap();
            h.push(std::cmp::Reverse(x * 2 + y));
            ans += 1;
        }
        ans
    }
}

// 1962. 移除石子使总数最小
pub mod n1962 {
    pub fn min_stone_sum(piles: Vec<i32>, k: i32) -> i32 {
        let mut h = std::collections::BinaryHeap::from(piles);
        for _ in 0..k {
            let top = h.pop().unwrap();
            h.push((top + 1) / 2);
            if *h.peek().unwrap() == 1 {
                break;
            }
        }
        h.iter().sum()
    }
}

// 703. 数据流中的第 K 大元素
pub mod n703 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub struct KthLargest {
        pub k: usize,
        pub heap: BinaryHeap<Reverse<i32>>,
    }

    impl KthLargest {
        pub fn new(k: i32, nums: Vec<i32>) -> Self {
            let k = k as usize;
            let mut heap = BinaryHeap::new();
            for v in nums {
                heap.push(Reverse(v));
                if heap.len() > k {
                    heap.pop();
                }
            }
            Self { k, heap }
        }

        pub fn add(&mut self, val: i32) -> i32 {
            self.heap.push(Reverse(val));
            if self.heap.len() > self.k {
                self.heap.pop();
            }
            self.heap.peek().unwrap().0
        }
    }
}

// 3275. 第 K 近障碍物查询
pub mod n3275 {
    pub fn results_array(queries: Vec<Vec<i32>>, k: i32) -> Vec<i32> {
        let k = k as usize;
        let mut ans = vec![-1; queries.len()];
        let mut heap = std::collections::BinaryHeap::new();

        for (idx, q) in queries.into_iter().enumerate() {
            let d = q[0].abs() + q[1].abs();
            heap.push(d);

            if heap.len() > k {
                heap.pop();
            }
            if heap.len() == k {
                ans[idx] = *heap.peek().unwrap();
            }
        }
        ans
    }
}

// 1845. 座位预约管理系统
pub mod n1845 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub struct SeatManager {
        pub next: i32,
        pub available: BinaryHeap<Reverse<i32>>,
    }

    impl SeatManager {
        pub fn new(_n: i32) -> Self {
            SeatManager {
                next: 1,
                available: BinaryHeap::new(),
            }
        }

        pub fn reserve(&mut self) -> i32 {
            if let Some(Reverse(x)) = self.available.pop() {
                x
            } else {
                let ret = self.next;
                self.next += 1;
                ret
            }
        }

        pub fn unreserve(&mut self, seat_number: i32) {
            self.available.push(Reverse(seat_number));
        }
    }
}

// 2208. 将数组和减半的最少操作次数
pub mod n2208 {
    pub fn halve_array(nums: Vec<i32>) -> i32 {
        let mut heap = std::collections::BinaryHeap::new();

        // 如果最优解中最大的数 x 被缩小了 t 次，那么考虑缩小它之前的时刻，所有数都不超过 x/2^(t−1)，总和 ≤n⋅x/2^(t−1)。原始和的一半至少为 x/2，所以我们有 n⋅x/2^(t−1)>x/2，即 t<log(n) + 2。
        for &x in &nums {
            heap.push((x as i64) << 18);
        }

        let total: i64 = heap.iter().sum();
        let mut half = total / 2;
        let mut ans = 0;

        while half > 0 {
            let top = heap.pop().unwrap();
            let h = top / 2;
            half -= h;
            heap.push(h);
            ans += 1;
        }
        ans
    }
}

// 2233. K 次增加后的最大乘积
pub mod n2233 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    const MOD: i64 = 1_000_000_007;

    pub fn maximum_product(nums: Vec<i32>, k: i32) -> i32 {
        let mut heap: BinaryHeap<Reverse<i64>> = nums.iter().map(|&x| Reverse(x as i64)).collect();

        for _ in 0..k {
            let mut rev_val = heap.pop().unwrap();
            rev_val.0 += 1;
            heap.push(rev_val);
        }

        let mut ans: i64 = 1;
        for Reverse(v) in heap {
            ans = (ans * v).rem_euclid(MOD);
        }
        ans as i32
    }
}

// 3296. 移山所需的最少秒数
pub mod n3296 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn min_number_of_seconds(mountain_height: i32, worker_times: Vec<i32>) -> i64 {
        let mut heap: BinaryHeap<Reverse<(i64, i64, i64)>> = worker_times
            .into_iter()
            .map(|t| t as i64)
            .map(|t| Reverse((t, t, t)))
            .collect();

        let mut ans = 0;
        for _ in 0..mountain_height {
            let Reverse((total, cur, base)) = heap.pop().unwrap();
            ans = total;
            let new_cur = cur + base;
            let new_total = total + new_cur;
            heap.push(Reverse((new_total, new_cur, base)));
        }
        ans
    }
}

// 1942. 最小未被占据椅子的编号
pub mod n1942 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn smallest_chair(times: Vec<Vec<i32>>, target_friend: i32) -> i32 {
        let target_friend = target_friend as usize;
        const MAX_TIME: usize = 100_000;
        // events[time]: (离开的朋友id列表, 到达的朋友id列表)
        let mut events: Vec<(Vec<usize>, Vec<usize>)> = vec![(vec![], vec![]); MAX_TIME + 1];
        for (id, t) in times.iter().enumerate() {
            let l = t[0] as usize;
            let r = t[1] as usize;
            events[r].0.push(id);
            events[l].1.push(id);
        }

        // 空闲椅子小根堆
        let mut free_chairs = BinaryHeap::new();
        for chair in 0..times.len() {
            free_chairs.push(Reverse(chair as i32));
        }

        let mut belong = vec![0i32; times.len()];

        for e in events {
            // 第一步：离开的人归还椅子
            for &id in &e.0 {
                free_chairs.push(Reverse(belong[id]));
            }
            // 第二步：新来的人分配最小椅子
            for &id in &e.1 {
                let chair = free_chairs.pop().unwrap().0;
                belong[id] = chair;
                if id == target_friend {
                    return chair;
                }
            }
        }
        0
    }
}

// 1801. 积压订单中的订单总数
pub mod n1801 {
    use std::collections::BinaryHeap;

    const MOD: i64 = 1_000_000_007;

    pub fn get_number_of_backlog_orders(orders: Vec<Vec<i32>>) -> i32 {
        // buy: 大顶堆
        let mut buy: BinaryHeap<(i32, i32)> = BinaryHeap::new();
        // sell: 小顶堆，Reverse包装
        let mut sell: BinaryHeap<std::cmp::Reverse<(i32, i32)>> = BinaryHeap::new();

        for ord in orders {
            let price = ord[0];
            let mut amount = ord[1];
            let is_buy = ord[2] == 0;

            if is_buy {
                // 买单：匹配价格 <= 当前price 的卖单
                while amount > 0 && !sell.is_empty() && sell.peek().unwrap().0.0 <= price {
                    let mut top = sell.pop().unwrap().0;
                    if top.1 > amount {
                        top.1 -= amount;
                        amount = 0;
                        sell.push(std::cmp::Reverse(top));
                    } else {
                        amount -= top.1;
                    }
                }
                if amount > 0 {
                    buy.push((price, amount));
                }
            } else {
                // 卖单：匹配价格 >= 当前price 的买单
                while amount > 0 && !buy.is_empty() && buy.peek().unwrap().0 >= price {
                    let mut top = buy.pop().unwrap();
                    if top.1 > amount {
                        top.1 -= amount;
                        amount = 0;
                        buy.push(top);
                    } else {
                        amount -= top.1;
                    }
                }
                if amount > 0 {
                    sell.push(std::cmp::Reverse((price, amount)));
                }
            }
        }

        let mut total: i64 = 0;
        for (_, amt) in buy {
            total = (total + amt as i64) % MOD;
        }
        for rev in sell {
            total = (total + rev.0.1 as i64) % MOD;
        }
        total as i32
    }
}

// 2406. 将区间分为最少组数
pub mod n2406 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn min_groups(mut intervals: Vec<Vec<i32>>) -> i32 {
        // 按区间左端点排序
        intervals.sort_by_key(|v| v[0]);
        // 小根堆，存区间右端点
        let mut heap = BinaryHeap::new();

        for seg in intervals {
            let l = seg[0];
            let r = seg[1];
            if let Some(&Reverse(top)) = heap.peek()
                && l > top
            {
                heap.pop();
            }
            heap.push(Reverse(r));
        }
        heap.len() as i32
    }
}

// 3478. 选出和最大的 K 个元素
pub mod n3478 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn find_max_sum(nums1: Vec<i32>, nums2: Vec<i32>, k: i32) -> Vec<i64> {
        let n = nums1.len();
        let mut a: Vec<(i32, i32, usize)> = nums1
            .into_iter()
            .zip(nums2)
            .enumerate()
            .map(|(idx, (x, y))| (x, y, idx))
            .collect();
        a.sort_unstable_by_key(|t| t.0);

        let mut ans = vec![0i64; n];
        let mut heap = BinaryHeap::new();
        let mut sum: i64 = 0;
        let k = k as usize;

        for i in 0..n {
            let (x, y, idx) = a[i];
            if i > 0 && x == a[i - 1].0 {
                ans[idx] = ans[a[i - 1].2];
            } else {
                ans[idx] = sum;
            }
            let y64 = y as i64;
            sum += y64;
            heap.push(Reverse(y64));
            if heap.len() > k {
                let popped = heap.pop().unwrap().0;
                sum -= popped;
            }
        }
        ans
    }
}

// 2462. 雇佣 K 位工人的总代价
pub mod n2462 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn total_cost(mut costs: Vec<i32>, k: i32, candidates: i32) -> i64 {
        let n = costs.len();
        let k = k as usize;
        let c = candidates as usize;

        // 如果选取了 k 个工人之后剩下的长度不够分给前后两个堆，或者说前后两个堆有重叠
        // 说明每个工人都可能会被选到，直接选前 k 小的就可以
        if 2 * c + k > n {
            costs.sort_unstable();
            return costs[..k].iter().map(|&v| v as i64).sum();
        }

        let mut left = BinaryHeap::new();
        let mut right = BinaryHeap::new();

        for idx in 0..c {
            left.push(Reverse(costs[idx]));
            right.push(Reverse(costs[n - 1 - idx]));
        }

        let mut res = 0i64;
        let mut l_ptr = c;
        let mut r_ptr = n - 1 - c;

        for _ in 0..k {
            if left.peek().unwrap() >= right.peek().unwrap() {
                // 选左边
                let Reverse(val) = left.pop().unwrap();
                res += val as i64;
                left.push(Reverse(costs[l_ptr]));
                l_ptr += 1;
            } else {
                // 选右边
                let Reverse(val) = right.pop().unwrap();
                res += val as i64;
                right.push(Reverse(costs[r_ptr]));
                r_ptr -= 1;
            }
        }
        res
    }
}

// 1834. 单线程 CPU
pub mod n1834 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn get_order(tasks: Vec<Vec<i32>>) -> Vec<i32> {
        let n = tasks.len();
        // 包装：(enqueue_time, processing_time, index)
        let mut a: Vec<(i32, i32, usize)> = tasks
            .into_iter()
            .enumerate()
            .map(|(idx, v)| (v[0], v[1], idx))
            .collect();
        // 按开始时间排序
        a.sort_unstable_by_key(|&(s, _, _)| s);

        let mut res = vec![0; n];
        // 小根堆：(processing_time, index)
        let mut heap = BinaryHeap::new();
        let mut time = a[0].0;
        let mut j = 0;
        let mut i = 0;

        while i < n {
            // 所有到时间的任务进堆
            while j < n && a[j].0 <= time {
                let (_, pt, idx) = a[j];
                heap.push(Reverse((pt, idx)));
                j += 1;
            }
            if heap.is_empty() {
                time = a[j].0;
            } else {
                let Reverse((pt, idx)) = heap.pop().unwrap();
                res[i] = idx as i32;
                i += 1;
                time += pt;
            }
        }
        res
    }
}

// 1792. 最大平均通过率
pub mod n1792 {
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    struct Item {
        pass: i32,
        total: i32,
    }

    impl Ord for Item {
        fn cmp(&self, other: &Self) -> Ordering {
            /*
            给一个班级(a,b)新增1名通过学生，通过率增量：
            Δ = (a+1)/(b+1) - a/b = (b - a) / [b * (b + 1)]
            我们要选出 Δ 更大的班级，也就是比较 Δ1 > Δ2：
            Δ₁ = (b₁ - a₁) / [b₁(b₁+1)]
            Δ₂ = (b₂ - a₂) / [b₂(b₂+1)]
            因为分母都是正数，不等号方向不变：
            (b₁−a₁) * b₂(b₂+1)  >  (b₂−a₂) * b₁(b₁+1)
            全部用i64整数运算，**避开浮点数精度、NaN问题**，和Java原版比较逻辑完全一致
            s1 = (self.b - self.a) * other.b * (other.b + 1)
            s2 = (other.b - other.a) * self.b * (self.b + 1)
            s1 > s2 ⇒ self的增量更大，堆优先弹出self
            */
            let s1 =
                (self.total - self.pass) as i64 * other.total as i64 * (other.total + 1) as i64;
            let s2 =
                (other.total - other.pass) as i64 * self.total as i64 * (self.total + 1) as i64;
            s1.cmp(&s2)
        }
    }

    impl PartialOrd for Item {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl PartialEq for Item {
        fn eq(&self, other: &Self) -> bool {
            self.cmp(other) == Ordering::Equal
        }
    }

    impl Eq for Item {}

    pub fn max_average_ratio(classes: Vec<Vec<i32>>, extra_students: i32) -> f64 {
        let mut heap: BinaryHeap<Item> = classes
            .into_iter()
            .map(|c| Item {
                pass: c[0],
                total: c[1],
            })
            .collect();

        for _ in 0..extra_students {
            let mut top = heap.pop().unwrap();
            top.pass += 1;
            top.total += 1;
            heap.push(top);
        }

        let sum: f64 = heap.iter().map(|x| x.pass as f64 / x.total as f64).sum();
        sum / heap.len() as f64
    }
}

// 23. 合并 K 个升序链表
pub mod n23 {
    // Definition for singly-linked list.
    #[derive(PartialEq, Eq)]
    pub struct ListNode {
        pub val: i32,
        pub next: Option<Box<ListNode>>,
    }

    impl ListNode {
        fn new(val: i32) -> Self {
            ListNode { next: None, val }
        }
    }

    use std::collections::BinaryHeap;

    impl PartialOrd for ListNode {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for ListNode {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.val.cmp(&other.val).reverse()
        }
    }

    pub fn merge_k_lists(lists: Vec<Option<Box<ListNode>>>) -> Option<Box<ListNode>> {
        let mut heap = BinaryHeap::new();
        for node in lists.into_iter().flatten() {
            heap.push(node);
        }
        let mut dummy = ListNode::new(0);
        let mut curr = &mut dummy;
        while let Some(mut node) = heap.pop() {
            let next = node.next.take();
            if let Some(node) = next {
                heap.push(node);
            }
            curr = curr.next.insert(node);
        }
        dummy.next
    }
}

pub mod n2931 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn max_spending(mut values: Vec<Vec<i32>>) -> i64 {
        let mut heap = BinaryHeap::new();
        // 小根堆，存 (当前末尾数值，values 的下标)
        for (idx, arr) in values.iter().enumerate() {
            heap.push(Reverse((*arr.last().unwrap(), idx)));
        }

        let total = values.len() * values[0].len();
        let mut ans = 0i64;

        for d in 1..=total {
            let Reverse((val, i)) = heap.pop().unwrap();
            ans += val as i64 * d as i64;
            values[i].pop();
            if let Some(&new_val) = values[i].last() {
                heap.push(Reverse((new_val, i)));
            }
        }
        ans
    }
}

// 3781. 二进制交换后的最大分数
pub mod n3781 {
    pub fn maximum_score(nums: Vec<i32>, s: String) -> i64 {
        let mut ans = 0;
        let mut h = std::collections::BinaryHeap::new();
        for (x, ch) in nums.into_iter().zip(s.chars()) {
            h.push(x);
            if ch == '1' {
                ans += h.pop().unwrap() as i64;
            }
        }
        ans
    }
}

// 502. IPO
pub mod n502 {
    pub fn find_maximized_capital(k: i32, mut w: i32, profits: Vec<i32>, capital: Vec<i32>) -> i32 {
        let n = profits.len();
        let mut list: Vec<(i32, i32)> = capital.into_iter().zip(profits).collect();
        // 按启动资金升序排序
        list.sort_by_key(|&(c, _)| c);

        let mut heap = std::collections::BinaryHeap::new();
        let mut i = 0;
        let mut k = k;

        while k > 0 {
            // 把当前资本w可以启动的项目全部入最大堆
            while i < n && list[i].0 <= w {
                heap.push(list[i].1);
                i += 1;
            }
            if heap.is_empty() {
                break;
            }
            w += heap.pop().unwrap();
            k -= 1;
        }
        w
    }
}

// 1705. 吃苹果的最大数目
pub mod n1705 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn eaten_apples(apples: Vec<i32>, days: Vec<i32>) -> i32 {
        let mut h: BinaryHeap<Reverse<(i32, i32)>> = BinaryHeap::new();
        let mut ans = 0;
        let mut i = 0;
        while i < apples.len() || !h.is_empty() {
            while let Some(&Reverse((rotten, _))) = h.peek() {
                if rotten > i as i32 {
                    break;
                }
                h.pop();
            }
            if i < apples.len() && apples[i] > 0 {
                let rotten = i as i32 + days[i];
                h.push(Reverse((rotten, apples[i])));
            }
            if let Some(mut top) = h.peek_mut() {
                ans += 1;
                top.0.1 -= 1;
            }
            if let Some(&Reverse((_, num))) = h.peek()
                && num == 0
            {
                h.pop();
            }
            i += 1;
        }
        ans
    }
}

// 1882. 使用服务器处理任务
pub mod n1882 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn assign_tasks(servers: Vec<i32>, tasks: Vec<i32>) -> Vec<i32> {
        // idle 闲服务器堆: Reverse((权重, idx)) 小根堆，优先权重小、下标小
        let mut idle: BinaryHeap<Reverse<(i32, usize)>> = servers
            .iter()
            .enumerate()
            .map(|(i, &w)| Reverse((w, i)))
            .collect();
        // busy 繁忙服务器堆: Reverse((结束时刻, idx)) 小根堆，最先结束的在前
        let mut busy: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
        let mut now: u64 = 0;
        let n = tasks.len();
        let mut ans = vec![0; n];

        // 把已经完成任务的服务器从 busy 移至 idle
        let release = |busy: &mut BinaryHeap<Reverse<(u64, usize)>>,
                       idle: &mut BinaryHeap<Reverse<(i32, usize)>>,
                       now: u64| {
            while let Some(&Reverse((end_time, idx))) = busy.peek() {
                if end_time > now {
                    break;
                }
                busy.pop();
                idle.push(Reverse((servers[idx], idx)));
            }
        };

        for (task_idx, &duration) in tasks.iter().enumerate() {
            now = now.max(task_idx as u64);
            release(&mut busy, &mut idle, now);

            if idle.is_empty() {
                // 跳到 busy 的堆顶时刻，从而保证我们有空闲服务器
                now = busy.peek().unwrap().0.0;
                release(&mut busy, &mut idle, now);
            }

            let Reverse((_, server_idx)) = idle.pop().unwrap();
            busy.push(Reverse((now + duration as u64, server_idx)));
            ans[task_idx] = server_idx as i32;
        }
        ans
    }
}

// 1354. 多次求和构造目标数组
pub mod n1354 {
    pub fn is_possible(target: Vec<i32>) -> bool {
        let mut heap = std::collections::BinaryHeap::new();
        let mut s: i64 = 0;
        for &v in &target {
            s += v as i64;
            heap.push(v as i64);
        }

        while *heap.peek().unwrap() > 1 {
            let x = heap.pop().unwrap();
            s -= x;

            if s == 0 || x <= s {
                return false;
            }
            // (x - 1) % s + 1 等价于 x 反复减 s，直到 <= s，余数为0时取s
            let nx = (x - 1).rem_euclid(s) + 1;
            s += nx;
            heap.push(nx);
        }
        true
    }
}

// 1353. 最多可以参加的会议数目
pub mod n1353 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn max_events(events: Vec<Vec<i32>>) -> i32 {
        let mx = events.iter().map(|e| e[1]).max().unwrap_or(0);
        let mut groups = vec![vec![]; (mx + 1) as usize];
        for e in events {
            let s = e[0] as usize;
            let end = e[1];
            groups[s].push(end);
        }

        let mut ans = 0;
        let mut h: BinaryHeap<Reverse<i32>> = BinaryHeap::new();

        for (i, g) in groups.into_iter().enumerate() {
            let day = i as i32;
            // 移除已经过期的会议
            while let Some(&Reverse(top)) = h.peek() {
                if top < day {
                    h.pop();
                } else {
                    break;
                }
            }
            // 把今天开始的会议加入堆
            for end in g {
                h.push(Reverse(end));
            }
            // 选结束最早的一个参加
            if !h.is_empty() {
                ans += 1;
                h.pop();
            }
        }
        ans
    }
}

// 632. 最小区间
pub mod n632 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn smallest_range(nums: Vec<Vec<i32>>) -> Vec<i32> {
        // 最小堆：Reverse((数值, 数组下标, 该数组内元素位置))
        let mut heap = BinaryHeap::with_capacity(nums.len());
        // 当前窗口里所有选中元素的最大值
        let mut right = i32::MIN;

        // 初始化：每个有序数组取第一个元素入堆
        for (idx, arr) in nums.iter().enumerate() {
            let val = arr[0];
            heap.push(Reverse((val, idx, 0)));
            right = right.max(val);
        }

        // 记录最优区间
        let mut ans_left = heap.peek().unwrap().0.0;
        let mut ans_right = right;

        // 循环条件：堆顶所在数组还有下一个元素可以推进
        while {
            let Reverse((_, arr_idx, pos)) = heap.peek().unwrap();
            pos + 1 < nums[*arr_idx].len()
        } {
            // 弹出当前最小元素
            let Reverse((_, arr_idx, pos)) = heap.pop().unwrap();
            // 取该数组的下一个更大元素
            let next_val = nums[arr_idx][pos + 1];
            heap.push(Reverse((next_val, arr_idx, pos + 1)));
            // 更新窗口最大值
            right = right.max(next_val);

            // 当前窗口左边界是堆顶最小值
            let curr_left = heap.peek().unwrap().0.0;
            // 如果新区间更短，更新答案
            if right - curr_left < ans_right - ans_left {
                ans_left = curr_left;
                ans_right = right;
            }
        }
        vec![ans_left, ans_right]
    }
}

// 2542. 最大子序列的分数
pub mod n2542 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn max_score(nums1: Vec<i32>, nums2: Vec<i32>, k: i32) -> i64 {
        let n = nums1.len();
        let k = k as usize;
        let mut ids = (0..n).collect::<Vec<_>>();
        // nums2 降序：nums2[j].cmp(&nums2[i])
        ids.sort_unstable_by(|&i, &j| nums2[j].cmp(&nums2[i]));

        let mut h = BinaryHeap::new();
        let mut sum = 0i64;
        for idx in 0..k {
            let val = nums1[ids[idx]];
            sum += val as i64;
            h.push(Reverse(val));
        }

        let mut ans = sum * nums2[ids[k - 1]] as i64;
        for i in k..n {
            let x = nums1[ids[i]];
            // Reverse 包裹，堆顶是最小的 nums1
            if x > h.peek().unwrap().0 {
                sum += (x - h.pop().unwrap().0) as i64;
                h.push(Reverse(x));
                ans = ans.max(sum * nums2[ids[i]] as i64);
            }
        }
        ans
    }
}

// 1383. 最大的团队表现值
pub mod n1383 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    const MOD: i64 = 1_000_000_007;

    pub fn max_performance(n: i32, speed: Vec<i32>, efficiency: Vec<i32>, k: i32) -> i32 {
        let n = n as usize;
        let k = k as usize;
        let mut ids: Vec<usize> = (0..n).collect();
        ids.sort_unstable_by(|&i, &j| efficiency[j].cmp(&efficiency[i]));

        let mut heap = BinaryHeap::new();
        let mut sum: i64 = 0;
        let mut res: i64 = 0;

        for &idx in &ids {
            let sp = speed[idx];
            let ef = efficiency[idx];

            heap.push(Reverse(sp));
            sum += sp as i64;

            if heap.len() > k {
                let popped = heap.pop().unwrap().0;
                sum -= popped as i64;
            }
            res = res.max(sum * ef as i64);
        }

        (res.rem_euclid(MOD)) as i32
    }
}

// 2402. 会议室 III
pub mod n2402 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn most_booked(n: i32, mut meetings: Vec<Vec<i32>>) -> i32 {
        let n = n as usize;
        // 按会议开始时间升序
        meetings.sort_by_key(|m| m[0]);

        // idle：空闲会议室，小根堆，编号从小到大
        let mut idle: BinaryHeap<Reverse<usize>> = (0..n).map(Reverse).collect();
        // using：(结束时间, 会议室id)，小根堆，先按结束时间；时间相同则编号小优先
        let mut using = BinaryHeap::new();
        let mut cnt = vec![0usize; n];

        for m in meetings {
            let start = m[0] as i64;
            let mut end = m[1] as i64;

            // 把在start前已经结束的会议室释放回空闲堆
            while let Some(&Reverse((e, id))) = using.peek() {
                if e <= start {
                    using.pop();
                    idle.push(Reverse(id));
                } else {
                    break;
                }
            }

            let room_id: usize;
            if let Some(Reverse(id)) = idle.pop() {
                room_id = id;
            } else {
                // 没有空闲，取最早结束的会议室
                let Reverse((e, id)) = using.pop().unwrap();
                room_id = id;
                end += e - start;
            }

            using.push(Reverse((end, room_id)));
            cnt[room_id] += 1;
        }

        // 找次数最多；次数相同取编号最小
        cnt.iter()
            .enumerate()
            .max_by_key(|&(i, &c)| (c, usize::MAX - i))
            .unwrap()
            .0 as i32
    }
}

// 2503. 矩阵查询可获得的最大分数
pub mod n2503 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn max_points(mut grid: Vec<Vec<i32>>, queries: Vec<i32>) -> Vec<i32> {
        let m = grid.len();
        let n = grid[0].len();
        let mut ans = vec![0; queries.len()];

        // 离线处理：保存 (查询值, 原下标)，之后按查询值升序
        let mut qs: Vec<_> = queries
            .into_iter()
            .enumerate()
            .map(|(idx, val)| (val, idx))
            .collect();
        qs.sort_unstable_by_key(|&(v, _)| v);

        // 最小堆 Reverse((格子值, i, j))
        let mut heap = BinaryHeap::new();
        heap.push(Reverse((grid[0][0], 0, 0)));
        grid[0][0] = 0; // 原地标记已访问，等价vis数组

        let mut cnt = 0;
        const DIRS: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

        for (q_val, q_idx) in qs {
            // 把所有小于当前查询值的格子取出、扩散
            while let Some(&Reverse((v, i, j))) = heap.peek() {
                if v >= q_val {
                    break;
                }
                heap.pop();
                cnt += 1;
                for &(dx, dy) in &DIRS {
                    let ni = i as isize + dx;
                    let nj = j as isize + dy;
                    if ni >= 0 && ni < m as isize && nj >= 0 && nj < n as isize {
                        let ni = ni as usize;
                        let nj = nj as usize;
                        if grid[ni][nj] != 0 {
                            heap.push(Reverse((grid[ni][nj], ni, nj)));
                            grid[ni][nj] = 0;
                        }
                    }
                }
            }
            ans[q_idx] = cnt;
        }
        ans
    }
}

// 2163. 删除元素后和的最小差值
pub mod n2163 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    /// 思路：分成三段，前i选n个最小，i+1后面选n个最大，求 min(pre_min - suf_max)
    pub fn minimum_difference(nums: Vec<i32>) -> i64 {
        let m = nums.len();
        let n = m / 3;

        // suf_max[i] = nums[i..] 里面选 n 个数的最大和（小根堆维护）
        let mut suf_max = vec![0i64; m - n + 1];
        let mut min_h: BinaryHeap<Reverse<i64>> =
            nums[m - n..].iter().map(|&v| Reverse(v as i64)).collect();
        suf_max[m - n] = nums[m - n..].iter().map(|&x| x as i64).sum();

        // 倒着遍历，从 m-n-1 到 n
        for i in (n..m - n).rev() {
            let val = nums[i] as i64;
            let &Reverse(top) = min_h.peek().unwrap();
            if val > top {
                min_h.pop();
                min_h.push(Reverse(val));
                suf_max[i] = suf_max[i + 1] + val - top;
            } else {
                suf_max[i] = suf_max[i + 1];
            }
        }

        // pre_min：前面选 n 个的最小和，大根堆（BinaryHeap默认大根）
        let mut max_h: BinaryHeap<i64> = nums[0..n].iter().map(|&x| x as i64).collect();
        let mut pre_min: i64 = nums[0..n].iter().map(|&x| x as i64).sum();
        let mut ans: i64 = pre_min - suf_max[n];

        for i in n..m - n {
            let val = nums[i] as i64;
            let top = *max_h.peek().unwrap();
            if val < top {
                max_h.pop();
                max_h.push(val);
                pre_min = pre_min - top + val;
            }
            ans = ans.min(pre_min - suf_max[i + 1]);
        }
        ans
    }
}

// 857. 雇佣 K 名工人的最低成本
pub mod n857 {
    pub fn mincost_to_hire_workers(quality: Vec<i32>, wage: Vec<i32>, k: i32) -> f64 {
        let k = k as usize;
        let mut pairs: Vec<(f64, i32)> = quality
            .into_iter()
            .zip(wage)
            .map(|(q, w)| (w as f64 / q as f64, q))
            .collect();
        // 按时薪比 r = w/q 升序排序
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        let mut heap = std::collections::BinaryHeap::new();
        let mut sum_q = 0i64;
        // 先取前k个
        for &(_, q) in pairs.iter().take(k) {
            sum_q += q as i64;
            heap.push(q);
        }
        // 初始答案
        let mut ans = sum_q as f64 * pairs[k - 1].0;

        for &(r, q) in pairs.iter().skip(k) {
            // 当前质量比堆顶更小，可以替换
            if q < *heap.peek().unwrap() {
                let pop_q = heap.pop().unwrap();
                sum_q -= pop_q as i64 - q as i64;
                heap.push(q);
                ans = ans.min(sum_q as f64 * r);
            }
        }
        ans
    }
}

// 1606. 找到处理最多请求的服务器
pub mod n1606 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn busiest_servers(k: i32, arrival: Vec<i32>, load: Vec<i32>) -> Vec<i32> {
        let n = arrival.len() as i32;
        if k >= n {
            return (0..n).collect();
        }

        // idle: 虚拟编号，小根堆
        let mut idle: BinaryHeap<Reverse<i32>> = (0..k).map(Reverse).collect();
        // busy: (结束时间, 服务器编号)，小根堆
        let mut busy: BinaryHeap<Reverse<(i64, i32)>> = BinaryHeap::new();
        let mut cnt = vec![0; k as usize];
        let mut max_cnt = 0;
        let mut ans = Vec::new();

        for i in 0..n {
            let t = arrival[i as usize];
            let d = load[i as usize];

            // 释放已经完工的服务器
            while let Some(&Reverse((end, _))) = busy.peek() {
                if end as i32 > t {
                    break;
                }
                let Reverse((_, j)) = busy.pop().unwrap();
                // 虚拟编号： i + (j - i) % k
                let virt = i + (j - i).rem_euclid(k);
                idle.push(Reverse(virt));
            }

            if idle.is_empty() {
                continue;
            }

            let virt = idle.pop().unwrap().0;
            let j = virt.rem_euclid(k);
            let finish = t as i64 + d as i64;
            busy.push(Reverse((finish, j)));

            cnt[j as usize] += 1;
            let c = cnt[j as usize];
            if c > max_cnt {
                max_cnt = c;
                ans.clear();
                ans.push(j);
            } else if c == max_cnt {
                ans.push(j);
            }
        }
        ans
    }
}

// 1851. 包含每个查询的最小区间
pub mod n1851 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn min_interval(mut intervals: Vec<Vec<i32>>, queries: Vec<i32>) -> Vec<i32> {
        let n = queries.len();
        // 查询下标，按查询值排序
        let mut q_idx: Vec<usize> = (0..n).collect();
        q_idx.sort_by_key(|&i| queries[i]);
        // 区间按左端点升序
        intervals.sort_by_key(|v| v[0]);

        // 小根堆：(长度, l, r)
        let mut pq: BinaryHeap<Reverse<(i32, i32, i32)>> = BinaryHeap::new();
        let mut res = vec![-1; n];
        let mut i = 0;

        for &qi in &q_idx {
            let q = queries[qi];
            // 左端点 <= q 的全部入堆
            while i < intervals.len() && intervals[i][0] <= q {
                let l = intervals[i][0];
                let r = intervals[i][1];
                let len = r - l + 1;
                pq.push(Reverse((len, l, r)));
                i += 1;
            }
            // 右端点小于 q，过期弹出
            while let Some(&Reverse((_, _, r))) = pq.peek() {
                if r < q {
                    pq.pop();
                } else {
                    break;
                }
            }
            if let Some(&Reverse((sz, _, _))) = pq.peek() {
                res[qi] = sz;
            }
        }
        res
    }
}

// 407. 接雨水 II
pub mod n407 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    /// 核心思想：最小堆 + 木桶短板原理
    /// 水容量由包围区域最低的边界高度决定
    pub fn trap_rain_water(mut height_map: Vec<Vec<i32>>) -> i32 {
        let m = height_map.len();
        if m == 0 {
            return 0;
        }
        let n = height_map[0].len();

        // 小根堆：(边界高度, 行号, 列号)
        let mut heap = BinaryHeap::new();

        // 四周边界无法蓄水，全部入堆，标记为 -1 代表已访问
        for (i, height_row) in height_map.iter_mut().enumerate().take(m) {
            for (j, height) in height_row.iter_mut().enumerate().take(n) {
                if i == 0 || i == m - 1 || j == 0 || j == n - 1 {
                    heap.push(Reverse((*height, i, j)));
                    *height = -1;
                }
            }
        }

        // 四个方向：上下左右
        let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        let mut ans = 0;

        // 不断取出当前最低围墙向外扩散
        while let Some(Reverse((min_h, i, j))) = heap.pop() {
            for (dx, dy) in dirs {
                let x = i as isize + dx;
                let y = j as isize + dy;

                // 校验坐标范围
                if x >= 0 && x < m as isize && y >= 0 && y < n as isize {
                    let xi = x as usize;
                    let yj = y as usize;

                    // 还没有访问过的格子
                    if height_map[xi][yj] >= 0 {
                        let v = height_map[xi][yj];
                        // 短板高于当前格子，则可以蓄水
                        ans += std::cmp::max(min_h - v, 0);

                        // 新围墙高度取两者较大值
                        let new_border = std::cmp::max(min_h, v);
                        heap.push(Reverse((new_border, xi, yj)));

                        // 标记已访问
                        height_map[xi][yj] = -1;
                    }
                }
            }
        }
        ans
    }
}

// 2940. 找到 Alice 和 Bob 可以相遇的建筑
pub mod n2940 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn leftmost_building_queries(heights: Vec<i32>, queries: Vec<Vec<i32>>) -> Vec<i32> {
        let n = heights.len();
        // 答案数组，初始全部为 -1
        let mut ans = vec![-1; queries.len()];
        // qs[b]：在位置 b 挂起的离线查询 (需要的高度, 查询编号)
        let mut qs: Vec<Vec<(i32, usize)>> = vec![vec![]; n];

        // 预处理每一个查询
        for (qi, q) in queries.into_iter().enumerate() {
            let mut a = q[0] as usize;
            let mut b = q[1] as usize;
            // 保证 a <= b
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            // 情况一：a 本身就可以直接跳到 b
            if a == b || heights[a] < heights[b] {
                ans[qi] = b as i32;
            }
            // 情况二：需要继续向右找更高建筑，离线存到 qs[b]
            else {
                qs[b].push((heights[a], qi));
            }
        }

        // 最小堆：(目标高度，查询下标)，Reverse 实现小根堆
        let mut heap: BinaryHeap<Reverse<(i32, usize)>> = BinaryHeap::new();

        // 依次遍历每一栋楼房 i
        for (i, &x) in heights.iter().enumerate() {
            // 堆顶是要求高度最小的查询
            // 如果当前楼房高度 > 堆顶要求高度：可以作为答案
            while let Some(&Reverse((val, _))) = heap.peek() {
                if val < x {
                    // 取出，填写答案
                    let Reverse((_, qidx)) = heap.pop().unwrap();
                    ans[qidx] = i as i32;
                } else {
                    // 堆顶都满足不了，后面更大的更不用看
                    break;
                }
            }

            // 将挂在当前位置 i 的离线查询压入堆，等待后续更高楼房
            for &(v, qid) in &qs[i] {
                heap.push(Reverse((v, qid)));
            }
        }

        ans
    }
}

// 3399. 字符相同的最短子字符串 II
pub mod n3399 {
    pub fn min_length(s: String, num_ops: i32) -> i32 {
        let n = s.len();
        let bytes = s.as_bytes();

        // 统计变成交错 0/1 串需要修改的数量
        // 两种模式：下标 i 期望 bit = i % 2，或者 1 - i % 2
        let mut flip = 0;
        for (i, &b) in bytes.iter().enumerate() {
            let expected = (i as u8) & 1;
            let actual = b & 1;
            if actual != expected {
                flip += 1;
            }
        }
        let min_cost = std::cmp::min(flip, n as i32 - flip);

        // 可以全部改成交替串，答案直接为 1
        if min_cost <= num_ops {
            return 1;
        }

        // 第一步：切出连续相同字符段
        let mut segments = Vec::new();
        let mut len = 1;
        for i in 1..n {
            if bytes[i] == bytes[i - 1] {
                len += 1;
            } else {
                segments.push(len);
                len = 1;
            }
        }
        segments.push(len);

        // 大根堆：(分割之后最大块长度, 原始总长, 已经切为 seg 段)
        // 对应原 python: (-k, k, seg)
        let mut heap = std::collections::BinaryHeap::new();
        for &k in &segments {
            heap.push((k, k, 1));
        }

        let mut remain = num_ops;
        while remain > 0 {
            // 取出当前分割后最长的块
            let (current_max, original, seg) = heap.pop().unwrap();

            // 如果分割之后最长已经是 2，再怎么切最小也只能是 2
            if current_max == 2 {
                return 2;
            }

            // 再多切一段： seg + 1
            let new_seg = seg + 1;
            let new_max_len = original / new_seg;
            heap.push((new_max_len, original, new_seg));

            remain -= 1;
        }

        // 所有操作用完，堆顶就是剩余最大段
        heap.peek().unwrap().0
    }
}

// 3266. K 次乘运算后的最终数组 II
pub mod n3266 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    const MOD: i64 = 1_000_000_007;

    fn qpow(mut a: i64, mut b: i64) -> i64 {
        let mut res = 1;
        while b > 0 {
            if b.rem_euclid(2) == 1 {
                res = (res * a).rem_euclid(MOD);
            }
            a = (a * a).rem_euclid(MOD);
            b /= 2;
        }
        res
    }

    pub fn get_final_state(mut nums: Vec<i32>, k: i32, multiplier: i32) -> Vec<i32> {
        if multiplier == 1 {
            return nums;
        }
        let mut k = k as i64;
        let multiplier = multiplier as i64;
        let n = nums.len() as i64;
        let mx = *nums.iter().max().unwrap() as i64;

        // min-heap: Reverse<(value, index)>
        let mut heap: BinaryHeap<Reverse<(i64, usize)>> = nums
            .iter()
            .enumerate()
            .map(|(i, &val)| Reverse((val as i64, i)))
            .collect();

        while k > 0 && heap.peek().unwrap().0.0 < mx {
            let (x, idx) = heap.pop().unwrap().0;
            heap.push(Reverse((x * multiplier, idx)));
            k -= 1;
        }

        let q = k / n;
        let r = k.rem_euclid(n);

        // 从小到大弹出，前 r 个多乘一次
        for i in 0..n {
            let Reverse((val, idx)) = heap.pop().unwrap();
            let exp = q + if i < r { 1 } else { 0 };
            let v = (val.rem_euclid(MOD) * qpow(multiplier, exp)).rem_euclid(MOD);
            nums[idx] = v as i32;
        }
        nums
    }
}

// 1675. 数组的最小偏移量
pub mod n1675 {
    pub fn minimum_deviation(nums: Vec<i32>) -> i32 {
        let mut set = std::collections::BTreeSet::new();
        for &num in &nums {
            if num % 2 == 0 {
                set.insert(num);
            } else {
                set.insert(num * 2);
            }
        }

        let mut res = *set.last().unwrap() - *set.first().unwrap();

        while res > 0 {
            let max = *set.last().unwrap();
            if max % 2 != 0 {
                break;
            }
            set.remove(&max);
            set.insert(max / 2);
            let new_diff = *set.last().unwrap() - *set.first().unwrap();
            res = res.min(new_diff);
        }
        res
    }
}

// 2617. 网格图中最少访问的格子数
pub mod n2617 {
    use std::collections::BinaryHeap;

    pub fn minimum_visited_cells(grid: Vec<Vec<i32>>) -> i32 {
        // 最小堆包装：BinaryHeap 默认大根堆，用 Reverse 转为小根堆
        use std::cmp::Reverse;
        // 代表无穷大，防止溢出，取一半 i32 最大值
        const INF: i32 = i32::MAX / 2;

        let m = grid.len();
        if m == 0 {
            return -1;
        }
        let n = grid[0].len();

        // col_heaps[j]：第 j 列的最小堆
        // 元素：(到达步数, 最远能到达的行号 i_max)
        let mut col_heaps: Vec<BinaryHeap<Reverse<(i32, usize)>>> = vec![BinaryHeap::new(); n];

        // 保存终点答案
        let mut final_f = INF;

        // 逐行遍历 i：行下标
        for (i, _) in grid.iter().enumerate().take(m) {
            // 当前行的最小堆
            // (到达步数, 最远能到达的列号 j_max)
            let mut row_h: BinaryHeap<Reverse<(i32, usize)>> = BinaryHeap::new();

            // 遍历本行每一列 j
            for j in 0..n {
                // 当前格子数值：能向右 / 向下跳多少格
                let g = grid[i][j] as usize;
                // 获取本列对应的堆引用
                let col_h = &mut col_heaps[j];

                // ========== 清理行堆 ==========
                // 堆顶记录的最远列小于当前 j：代表这个记录到不了这里，直接弹出丢弃
                while let Some(&Reverse((_, maxj))) = row_h.peek() {
                    if maxj < j {
                        row_h.pop();
                    } else {
                        break;
                    }
                }

                // ========== 清理列堆 ==========
                // 堆顶记录的最远行小于当前 i：失效，弹出
                while let Some(&Reverse((_, maxi))) = col_h.peek() {
                    if maxi < i {
                        col_h.pop();
                    } else {
                        break;
                    }
                }

                // ========== 初始化步数 f ==========
                // 起点 (0,0) 步数 = 1；其余初始化为无穷
                let mut f = if i == 0 && j == 0 { 1 } else { INF };

                // ========== 取最小步数 ==========
                // 从本行左边跳过来：堆顶步数 + 1
                if let Some(&Reverse((s, _))) = row_h.peek() {
                    f = f.min(s + 1);
                }
                // 从上边同列跳过来：堆顶步数 + 1
                if let Some(&Reverse((s, _))) = col_h.peek() {
                    f = f.min(s + 1);
                }

                // 如果是终点，记录答案
                if i == m - 1 && j == n - 1 {
                    final_f = f;
                }

                // ========== 入堆条件 ==========
                // g > 0 才可以继续向右、向下延伸；并且当前位置可达
                if g > 0 && f < INF {
                    // 向右最远：当前列 + g
                    let max_j = j + g;
                    row_h.push(Reverse((f, max_j)));

                    // 向下最远：当前行 + g
                    let max_i = i + g;
                    col_h.push(Reverse((f, max_i)));
                }
            }
        }

        // 如果终点可达返回步数，否则 -1
        if final_f < INF { final_f } else { -1 }
    }
}

// 2532. 过桥的时间
pub mod n2532 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn find_crossing_time(mut n: i32, k: i32, mut time: Vec<Vec<i32>>) -> i32 {
        let k = k as usize;
        // 按 leftToRight + rightToLeft 升序排序，保证工人优先级规则
        time.sort_by_key(|t| t[0] + t[2]);

        // work_l：左边放箱子中，Reverse 让就绪时间最小先出
        // work_r：右边拿旧箱子中，Reverse 让就绪时间最小先出
        let mut work_l: BinaryHeap<Reverse<(i32, usize)>> = BinaryHeap::new();
        let mut work_r: BinaryHeap<Reverse<(i32, usize)>> = BinaryHeap::new();

        // wait_l：左边空闲等待过桥；wait_r：右边空闲等待过桥
        // 存 (wid, Reverse(ready))，BinaryHeap 大根堆，下标大的工人优先过桥
        type WaitItem = (usize, Reverse<i32>);
        let mut wait_l: BinaryHeap<WaitItem> = BinaryHeap::new();
        let mut wait_r: BinaryHeap<WaitItem> = BinaryHeap::new();

        // 初始所有工人在左侧等待
        for i in 0..k {
            wait_l.push((i, Reverse(0)));
        }

        let mut cur = 0;

        while n > 0 {
            // 左边放箱完成，移入等待过桥队列
            while let Some(&Reverse((ready, wid))) = work_l.peek() {
                if ready > cur {
                    break;
                }
                work_l.pop();
                wait_l.push((wid, Reverse(ready)));
            }
            // 右边取箱完成，移入等待过桥队列
            while let Some(&Reverse((ready, wid))) = work_r.peek() {
                if ready > cur {
                    break;
                }
                work_r.pop();
                wait_r.push((wid, Reverse(ready)));
            }

            if !wait_r.is_empty() {
                // 右边优先过桥回左边
                let (wid, _) = wait_r.pop().unwrap();
                cur += time[wid][2];
                let ready = cur + time[wid][3];
                work_l.push(Reverse((ready, wid)));
            } else if !wait_l.is_empty() {
                // 左边过桥去右边拿旧箱子
                let (wid, _) = wait_l.pop().unwrap();
                cur += time[wid][0];
                let ready = cur + time[wid][1];
                work_r.push(Reverse((ready, wid)));
                n -= 1;
            } else {
                // 没人可以过桥，时间跳到下一个任务完成点
                let t1 = work_l.peek().map(|&Reverse((r, _))| r).unwrap_or(i32::MAX);
                let t2 = work_r.peek().map(|&Reverse((r, _))| r).unwrap_or(i32::MAX);
                cur = t1.min(t2);
            }
        }

        // 还有在右边正在拿箱子的工人，全部依次过桥返回左边
        while let Some(&Reverse((t, wid))) = work_r.peek() {
            work_r.pop();
            cur = cur.max(t) + time[wid][2];
        }

        cur
    }
}

// 855. 考场就座
pub mod n855 {
    use std::cmp::Ordering;
    use std::collections::{BTreeSet, BinaryHeap};

    /// 区间 [l, r]，存到堆里
    #[derive(Debug, Clone, Copy)]
    pub struct Interval {
        l: i32,
        r: i32,
    }

    impl Interval {
        /// 这个区间中间入座能得到的距离
        fn dist(&self) -> i32 {
            (self.r - self.l) / 2
        }
    }

    /// 自定义排序：
    /// 距离大的优先；距离相等则左端点更小优先
    impl Ord for Interval {
        fn cmp(&self, other: &Self) -> Ordering {
            let d1 = self.dist();
            let d2 = other.dist();
            if d1 != d2 {
                d1.cmp(&d2)
            } else {
                self.l.cmp(&other.l).reverse()
            }
        }
    }

    impl PartialOrd for Interval {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl PartialEq for Interval {
        fn eq(&self, other: &Self) -> bool {
            self.cmp(other) == Ordering::Equal
        }
    }

    impl Eq for Interval {}

    pub struct ExamRoom {
        n: i32,
        heap: BinaryHeap<Interval>,
        occupied: BTreeSet<i32>,
    }

    impl ExamRoom {
        pub fn new(n: i32) -> Self {
            ExamRoom {
                n,
                heap: BinaryHeap::new(),
                occupied: BTreeSet::new(),
            }
        }

        pub fn seat(&mut self) -> i32 {
            // 没人，直接坐 0
            if self.occupied.is_empty() {
                self.occupied.insert(0);
                return 0;
            }

            // 左边空位：0 ~ first；右边空位：last ~ n-1
            let first = *self.occupied.first().unwrap();
            let last = *self.occupied.last().unwrap();
            let d_left = first;
            let d_right = (self.n - 1) - last;

            // 清理无效区间，找到合法、中间距离最优的区间
            while !self.heap.is_empty() {
                let top = self.heap.peek().unwrap();
                let l = top.l;
                let r = top.r;

                // 校验区间是否有效：两端都存在，且 l 的后继恰好是 r
                let valid = self.occupied.contains(&l)
                    && self.occupied.contains(&r)
                    && self.occupied.range(l + 1..).next() == Some(&r);

                if !valid {
                    self.heap.pop();
                    continue;
                }

                let d_mid = top.dist();
                // 中间不如左右两端优，退回堆，走两端逻辑
                if d_mid <= d_left || d_mid < d_right {
                    break;
                }

                // 选中这个区间中间
                self.heap.pop();
                let mid = (l + r) / 2;
                self.heap.push(Interval { l, r: mid });
                self.heap.push(Interval { l: mid, r });
                self.occupied.insert(mid);
                return mid;
            }

            // 选左端或者右端
            let (l, r, sel) = if d_left < d_right {
                // 右边更优：坐最后一位
                (last, self.n - 1, self.n - 1)
            } else {
                // 左边更优或相等：坐 0
                (0, first, 0)
            };
            self.heap.push(Interval { l, r });
            self.occupied.insert(sel);
            sel
        }

        pub fn leave(&mut self, p: i32) {
            // 不是端点才需要合并左右
            if self.occupied.contains(&p)
                && Some(&p) != self.occupied.first()
                && Some(&p) != self.occupied.last()
            {
                let lower = *self.occupied.range(..p).next_back().unwrap();
                let higher = *self.occupied.range(p + 1..).next().unwrap();
                self.heap.push(Interval {
                    l: lower,
                    r: higher,
                });
            }
            self.occupied.remove(&p);
        }
    }
}

// 264. 丑数 II
pub mod n264 {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashSet};

    pub fn nth_ugly_number(n: i32) -> i32 {
        let factors = [2i64, 3i64, 5i64];
        let mut seen = HashSet::new();
        let mut heap = BinaryHeap::new();

        seen.insert(1i64);
        heap.push(Reverse(1i64));

        for _ in 0..n - 1 {
            let Reverse(curr) = heap.pop().unwrap();
            for &f in &factors {
                let nxt = curr * f;
                if !seen.contains(&nxt) {
                    seen.insert(nxt);
                    heap.push(Reverse(nxt));
                }
            }
        }

        let Reverse(ans) = heap.pop().unwrap();
        ans as i32
    }
}

// 378. 有序矩阵中第 K 小的元素
pub mod n378 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn kth_smallest(matrix: Vec<Vec<i32>>, k: i32) -> i32 {
        let n = matrix.len();
        // 小根堆：Reverse 包装，元素 (val, row_idx, col_idx)
        let mut heap = BinaryHeap::new();
        for (i, row) in matrix.iter().enumerate() {
            if !row.is_empty() {
                heap.push(Reverse((row[0], i, 0)));
            }
        }

        for _ in 0..k - 1 {
            let Reverse((_, x, y)) = heap.pop().unwrap();
            if y + 1 < n {
                heap.push(Reverse((matrix[x][y + 1], x, y + 1)));
            }
        }

        let Reverse((ans, _, _)) = heap.pop().unwrap();
        ans
    }
}

// 373. 查找和最小的 K 对数字
pub mod n373 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn k_smallest_pairs(nums1: Vec<i32>, nums2: Vec<i32>, k: i32) -> Vec<Vec<i32>> {
        let mut heap = BinaryHeap::new();
        // Reverse 变成小根堆：(sum, i, j)
        heap.push(Reverse((nums1[0] + nums2[0], 0usize, 0usize)));
        let mut ans = Vec::new();
        let k = k as usize;

        for _ in 0..k {
            let Reverse((_, i, j)) = heap.pop().unwrap();
            ans.push(vec![nums1[i], nums2[j]]);

            // j == 0 的时候才推下一行 i+1, j=0
            if j == 0 && i + 1 < nums1.len() {
                let sum = nums1[i + 1] + nums2[0];
                heap.push(Reverse((sum, i + 1, 0)));
            }
            // 右边 j+1
            if j + 1 < nums2.len() {
                let sum = nums1[i] + nums2[j + 1];
                heap.push(Reverse((sum, i, j + 1)));
            }
        }
        ans
    }
}

// 1439. 有序矩阵中的第 k 个最小数组和
pub mod n1439 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    /// 两个升序数组，返回和最小的前 k 个和
    fn k_smallest_pairs(nums1: &[i32], nums2: &[i32], k: usize) -> Vec<i32> {
        let mut ans = Vec::new();
        let mut heap = BinaryHeap::new();
        // Reverse 让 BinaryHeap 变成小根堆：(sum, i, j)
        heap.push(Reverse((nums1[0] + nums2[0], 0usize, 0usize)));

        while let Some(Reverse((_, i, j))) = heap.pop() {
            if ans.len() >= k {
                break;
            }
            ans.push(nums1[i] + nums2[j]);

            // 只在 j == 0 时往下走 i
            if j == 0 && i + 1 < nums1.len() {
                let s = nums1[i + 1] + nums2[0];
                heap.push(Reverse((s, i + 1, 0)));
            }
            if j + 1 < nums2.len() {
                let s = nums1[i] + nums2[j + 1];
                heap.push(Reverse((s, i, j + 1)));
            }
        }
        ans
    }

    pub fn kth_smallest(mat: Vec<Vec<i32>>, k: i32) -> i32 {
        let k = k as usize;
        let mut a = mat[0].iter().take(k).copied().collect::<Vec<_>>();
        for row in &mat[1..] {
            a = k_smallest_pairs(row, &a, k);
        }
        a[a.len() - 1]
    }
}

// 786. 第 K 个最小的质数分数
pub mod n786 {
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    #[derive(Debug, Clone, Copy)]
    struct Fraction<'a> {
        arr: &'a [i32],
        i: usize,
        j: usize,
    }

    impl<'a> Fraction<'a> {
        fn new(arr: &'a [i32], i: usize, j: usize) -> Self {
            Self { arr, i, j }
        }
    }

    impl<'a> Ord for Fraction<'a> {
        fn cmp(&self, other: &Self) -> Ordering {
            // 交叉相乘比较分数，避免浮点；BinaryHeap 默认是大根堆，本题需要小根堆
            let l = self.arr[self.i] as i64 * other.arr[other.j] as i64;
            let r = other.arr[other.i] as i64 * self.arr[self.j] as i64;
            l.cmp(&r).reverse()
        }
    }

    impl<'a> PartialOrd for Fraction<'a> {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl<'a> PartialEq for Fraction<'a> {
        fn eq(&self, other: &Self) -> bool {
            let l = self.arr[self.i] as i64 * other.arr[other.j] as i64;
            let r = other.arr[other.i] as i64 * self.arr[self.j] as i64;
            l == r
        }
    }

    impl<'a> Eq for Fraction<'a> {}

    pub fn kth_smallest_prime_fraction(arr: Vec<i32>, k: i32) -> Vec<i32> {
        let n = arr.len();
        let mut heap = BinaryHeap::new();
        // 初始 i=0，j 从 1 开始
        for j in 1..n {
            heap.push(Fraction::new(&arr, 0, j));
        }

        let k = k as usize;
        // 弹出 k-1 次
        for _ in 1..k {
            let top = heap.pop().unwrap();
            let x = top.i;
            let y = top.j;
            if x + 1 < y {
                heap.push(Fraction::new(&arr, x + 1, y));
            }
        }
        let ans = heap.peek().unwrap();
        vec![ans.arr[ans.i], ans.arr[ans.j]]
    }
}

// 2386. 找出数组的第 K 大和
pub mod n2386 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    /// 思路：
    /// 1. 所有正数求和得到最大子集和（k=1 的答案）
    /// 2. 负数转为绝对值：选这个元素等价于从总和减去它
    /// 3. 问题转化：求「损失」的第 k 小，最终答案 = 最大总和 - 第 k 小损失
    /// 4. 堆枚举损失，避免枚举全部子集
    pub fn k_sum(mut nums: Vec<i32>, k: i32) -> i64 {
        let n = nums.len();
        let mut total: i64 = 0;

        // 预处理：正数计入总和；负数取绝对值，统一看成“代价/损失”
        for x in &mut nums {
            if *x >= 0 {
                total += *x as i64;
            } else {
                *x = -*x;
            }
        }

        // 损失数组升序，方便从小代价开始扩展
        nums.sort_unstable();

        // 小根堆：(当前损失值, 当前下标)
        // Reverse 把 BinaryHeap（默认大根堆）转为小根堆，对齐 Python heapq
        let mut pq = BinaryHeap::new();
        pq.push(Reverse((nums[0] as i64, 0usize)));

        // ret 保存上一轮弹出的损失；k == 1 时循环不执行，ret = 0
        let mut ret = 0i64;

        // j 从 2 到 k：一共弹出 k-1 次
        for _ in 2..=k {
            let Reverse((t, i)) = pq.pop().unwrap();
            ret = t;

            // 已经到最后一个元素，无法继续扩展
            if i == n - 1 {
                continue;
            }
            let ni = i + 1;
            // 分支 1：新增选 nums[ni]
            pq.push(Reverse((t + nums[ni] as i64, ni)));
            // 分支 2：放弃 nums[i]，改为选 nums[ni]
            pq.push(Reverse((t - nums[i] as i64 + nums[ni] as i64, ni)));
        }

        // 最大总和减去第 k 小损失，就是第 k 大子集和
        total - ret
    }
}

// 767. 重构字符串
pub mod n767 {
    use std::collections::{BinaryHeap, HashMap};

    pub fn reorganize_string(s: String) -> String {
        let len = s.len();
        // 长度小于 2，直接返回
        if len < 2 {
            return s;
        }

        // 统计每个字符出现频次
        let mut cnt = HashMap::new();
        for ch in s.chars() {
            *cnt.entry(ch).or_insert(0) += 1;
        }

        // 拿到最大频次
        let max_cnt = *cnt.values().max().unwrap();
        // 若某个字符频次超过可容纳上限，必然无法构造，返回空串
        if max_cnt > len.div_ceil(2) {
            return String::new();
        }

        // BinaryHeap 是大根堆，(频次, 字符)，优先取出频次高的
        let mut heap: BinaryHeap<(usize, char)> = cnt.into_iter().map(|(k, v)| (v, k)).collect();
        let mut ans = Vec::with_capacity(len);

        // 堆里至少还有两个不同字符时，每次取一对
        while heap.len() > 1 {
            let (c1, ch1) = heap.pop().unwrap();
            let (c2, ch2) = heap.pop().unwrap();

            // 交替放入两个字符
            ans.push(ch1);
            ans.push(ch2);

            // 频次减一，还有剩余就重新压回堆
            if c1 - 1 > 0 {
                heap.push((c1 - 1, ch1));
            }
            if c2 - 1 > 0 {
                heap.push((c2 - 1, ch2));
            }
        }

        // 奇数长度时，堆最多剩一个字符，追加到末尾
        if let Some((_, ch)) = heap.pop() {
            ans.push(ch);
        }

        ans.into_iter().collect()
    }
}

// 1054. 距离相等的条形码
pub mod n1054 {
    use std::collections::{BinaryHeap, HashMap};

    pub fn rearrange_barcodes(barcodes: Vec<i32>) -> Vec<i32> {
        let mut cnt = HashMap::new();
        for &v in &barcodes {
            *cnt.entry(v).or_insert(0) += 1;
        }
        // BinaryHeap 默认大根堆：(频次, 值)
        let mut heap: BinaryHeap<(usize, i32)> = cnt.into_iter().map(|(k, v)| (v, k)).collect();
        let mut res = Vec::new();

        while heap.len() >= 2 {
            let (f1, v1) = heap.pop().unwrap();
            let (f2, v2) = heap.pop().unwrap();
            res.push(v1);
            res.push(v2);
            if f1 > 1 {
                heap.push((f1 - 1, v1));
            }
            if f2 > 1 {
                heap.push((f2 - 1, v2));
            }
        }
        // 剩下最后一个（奇数长度）
        if let Some((_, v)) = heap.pop() {
            res.push(v);
        }
        res
    }
}

// 1405. 最长快乐字符串
pub mod n1405 {
    pub fn longest_diverse_string(a: i32, b: i32, c: i32) -> String {
        // 大根堆，存 (剩余数量, 字符)
        let mut heap = std::collections::BinaryHeap::new();
        if a > 0 {
            heap.push((a, b'a'));
        }
        if b > 0 {
            heap.push((b, b'b'));
        }
        if c > 0 {
            heap.push((c, b'c'));
        }

        let mut res = Vec::new();

        while let Some((mut cnt, ch)) = heap.pop() {
            // 末尾已经连续两个相同，不能选当前字符
            if res.len() >= 2 && res[res.len() - 2] == ch && res[res.len() - 1] == ch {
                // 尝试取第二多的字符
                if let Some((mut cnt2, ch2)) = heap.pop() {
                    res.push(ch2);
                    cnt2 -= 1;
                    if cnt2 > 0 {
                        heap.push((cnt2, ch2));
                    }
                    heap.push((cnt, ch));
                } else {
                    // 没有其他字符可选，直接退出
                    break;
                }
            } else {
                // 可以放入当前最多的字符
                res.push(ch);
                cnt -= 1;
                if cnt > 0 {
                    heap.push((cnt, ch));
                }
            }
        }

        String::from_utf8(res).unwrap()
    }
}

// 3081. 替换字符串中的问号使分数最小
pub mod n3081 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn minimize_string_value(s: String) -> String {
        // 统计原始各个小写字母频次
        let mut freq = [0i32; 26];
        for ch in s.chars() {
            if ch != '?' {
                let idx = (ch as u8 - b'a') as usize;
                freq[idx] += 1;
            }
        }

        // 小根堆：(频次, 字符)
        let mut heap = BinaryHeap::new();
        for (i, &ch_count) in freq.iter().enumerate() {
            let c = (b'a' + i as u8) as char;
            heap.push(Reverse((ch_count, c)));
        }

        // 先算出问号数量
        let q_cnt = s.chars().filter(|&ch| ch == '?').count();
        let mut t = Vec::with_capacity(q_cnt);

        for _ in 0..q_cnt {
            let Reverse((f, c)) = heap.pop().unwrap();
            t.push(c);
            heap.push(Reverse((f + 1, c)));
        }

        // 对选出字符排序，保证填入之后字典序最小
        t.sort_unstable();

        // 遍历原字符串填充问号
        let mut ans = String::with_capacity(s.len());
        let mut iter = t.into_iter();
        for ch in s.chars() {
            if ch == '?' {
                ans.push(iter.next().unwrap());
            } else {
                ans.push(ch);
            }
        }
        ans
    }
}

// 621. 任务调度器
pub mod n621 {
    use std::collections::{BinaryHeap, VecDeque};

    pub fn least_interval(tasks: Vec<char>, n: i32) -> i32 {
        // 哈希表：统计每种任务出现多少次
        let mut freq = std::collections::HashMap::new();
        for c in tasks {
            *freq.entry(c).or_insert(0) += 1;
        }

        // BinaryHeap 是 Rust 的大根堆
        // 只存频次，调度优先选次数最多的任务
        let mut heap = BinaryHeap::new();
        for &cnt in freq.values() {
            heap.push(cnt);
        }

        // 一个周期：任务本身 + n 个冷却间隔
        let cycle = n + 1;
        let mut res = 0;

        // 还有任务没做完，继续循环调度
        while !heap.is_empty() {
            // 临时队列：本轮取出的频次先放这里，本轮结束再放回堆
            // 防止同一个任务在同一个周期内被重复取出（冷却违规）
            let mut temp = VecDeque::new();
            let mut count = 0; // 本轮实际调度的任务数量

            // 一轮最多尝试安排 cycle 个任务
            for _ in 0..cycle {
                if let Some(v) = heap.pop() {
                    temp.push_back(v);
                    count += 1;
                }
            }

            // 本轮执行完，每个任务次数 -1
            // 如果还有剩余次数，放回堆，下一轮再调度
            while let Some(mut f) = temp.pop_front() {
                f -= 1;
                if f > 0 {
                    heap.push(f);
                }
            }

            // 关键判断：
            // 堆空 → 最后一批任务，不需要补齐空闲时间，只加实际任务数
            // 堆不空 → 后面还有任务，本轮必须占满整个周期（可能有 idle）
            res += if heap.is_empty() { count } else { cycle };
        }

        res
    }
}

// 1642. 可以到达的最远建筑
pub mod n1642 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn furthest_building(heights: Vec<i32>, bricks: i32, ladders: i32) -> i32 {
        let n = heights.len();
        // 小根堆，保存选择用梯子的高度差
        let mut heap = BinaryHeap::new();
        // 累计需要消耗的砖块总数
        let mut sum_h = 0;

        for i in 1..n {
            // 当前建筑与前一栋的高度差
            let delta_h = heights[i] - heights[i - 1];
            if delta_h > 0 {
                // 向上爬升，先尝试分配梯子，高度差入小根堆
                heap.push(Reverse(delta_h));

                // 梯子数量用尽：把已经分配梯子里最小的那段爬升，替换成砖块
                if heap.len() > ladders as usize {
                    let Reverse(val) = heap.pop().unwrap();
                    sum_h += val;
                }

                // 砖块总量不足以支撑，最远只能到达 i-1
                if sum_h > bricks {
                    return (i - 1) as i32;
                }
            }
        }
        // 全部建筑都可以到达
        (n - 1) as i32
    }
}

// 630. 课程表 III
pub mod n630 {
    pub fn schedule_course(mut courses: Vec<Vec<i32>>) -> i32 {
        // 按照 last_day 升序排序
        courses.sort_by_key(|c| c[1]);
        let mut heap = std::collections::BinaryHeap::new(); // 最大堆
        let mut day = 0;

        for course in courses {
            let duration = course[0];
            let last_day = course[1];

            if day + duration <= last_day {
                day += duration;
                heap.push(duration);
            } else {
                // 堆不为空，并且当前课程耗时比之前最长的课程更短 -> 反悔替换
                if let Some(&max_d) = heap.peek()
                    && duration < max_d
                {
                    day -= max_d - duration;
                    heap.pop();
                    heap.push(duration);
                }
            }
        }
        heap.len() as i32
    }
}

// 871. 最低加油次数
pub mod n871 {
    pub fn min_refuel_stops(target: i32, start_fuel: i32, mut stations: Vec<Vec<i32>>) -> i32 {
        // 将终点也当作油量为0的站点追加进来，统一循环处理
        stations.push(vec![target, 0]);
        // ans：加油次数
        let mut ans = 0;
        // miles：当前最多能够到达的最远距离
        let mut miles = start_fuel;
        // BinaryHeap 是最大堆，保存路过加油站的油量
        let mut fuel_heap = std::collections::BinaryHeap::new();

        for station in stations {
            let position = station[0];
            let fuel = station[1];

            // 当前最远到达距离达不到该站点，回溯，从之前经过的加油站选油量最大的补充
            while miles < position && !fuel_heap.is_empty() {
                miles += fuel_heap.pop().unwrap();
                ans += 1;
            }
            // 把所有之前加油站的油都用上依旧无法到达，直接返回 -1
            if miles < position {
                return -1;
            }
            // 当前加油站先不加油，将油量存入堆，后续缺油的时候再来选择使用
            fuel_heap.push(fuel);
        }
        ans
    }
}

// 3362. 零数组变换 III
pub mod n3362 {
    pub fn max_removal(nums: Vec<i32>, mut queries: Vec<Vec<i32>>) -> i32 {
        // 按区间左端点排序
        queries.sort_by_key(|q| q[0]);
        let n = nums.len();
        let mut diff = vec![0; n + 1];
        let mut heap = std::collections::BinaryHeap::new(); // 最大堆：存右端点
        let mut sum_d = 0;
        let mut j = 0;

        for i in 0..n {
            sum_d += diff[i];
            // 把左端点 <= i 的区间入堆
            while j < queries.len() && queries[j][0] <= i as i32 {
                heap.push(queries[j][1]);
                j += 1;
            }
            // 贪心：选右端尽可能大的区间补上缺口
            while sum_d < nums[i] && !heap.is_empty() && *heap.peek().unwrap() >= i as i32 {
                let r = heap.pop().unwrap();
                sum_d += 1;
                diff[(r + 1) as usize] -= 1;
            }
            // 无法满足，返回 -1
            if sum_d < nums[i] {
                return -1;
            }
        }
        // 剩下堆里的就是可以删掉的查询数量
        heap.len() as i32
    }
}

// 2349. 设计数字容器系统
pub mod n2349 {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap};

    pub struct NumberContainers {
        index_to_num: HashMap<i32, i32>,
        num_to_heap: HashMap<i32, BinaryHeap<Reverse<i32>>>,
    }

    impl Default for NumberContainers {
        fn default() -> Self {
            Self::new()
        }
    }

    impl NumberContainers {
        pub fn new() -> Self {
            Self {
                index_to_num: HashMap::new(),
                num_to_heap: HashMap::new(),
            }
        }

        pub fn change(&mut self, index: i32, number: i32) {
            self.index_to_num.insert(index, number);
            self.num_to_heap
                .entry(number)
                .or_default()
                .push(Reverse(index));
        }

        pub fn find(&mut self, number: i32) -> i32 {
            let Some(heap) = self.num_to_heap.get_mut(&number) else {
                return -1;
            };
            while let Some(&Reverse(top)) = heap.peek() {
                if self.index_to_num.get(&top) == Some(&number) {
                    return top;
                } else {
                    heap.pop();
                }
            }
            -1
        }
    }
}

// 3885. 设计事件管理器
pub mod n3885 {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap};

    pub struct EventManager {
        // event_id -> 当前优先级
        id_to_priority: HashMap<i32, i32>,
        // (优先级, Reverse<事件 ID>)
        // 优先级越大越先；优先级相同时，ID 越小越先
        heap: BinaryHeap<(i32, Reverse<i32>)>,
    }

    impl EventManager {
        pub fn new(events: Vec<Vec<i32>>) -> Self {
            let mut id_to_priority = HashMap::new();
            let mut heap = BinaryHeap::new();

            for event in events {
                let event_id = event[0];
                let priority = event[1];

                id_to_priority.insert(event_id, priority);
                heap.push((priority, Reverse(event_id)));
            }

            Self {
                id_to_priority,
                heap,
            }
        }

        pub fn update_priority(&mut self, event_id: i32, new_priority: i32) {
            self.id_to_priority.insert(event_id, new_priority);
            self.heap.push((new_priority, Reverse(event_id)));
        }

        pub fn poll_highest(&mut self) -> i32 {
            while let Some((priority, Reverse(event_id))) = self.heap.pop() {
                // 与当前优先级一致，说明这是有效记录
                if self
                    .id_to_priority
                    .get(&event_id)
                    .is_some_and(|&current| current == priority)
                {
                    self.id_to_priority.remove(&event_id);
                    return event_id;
                }

                // 否则是旧优先级记录，继续弹出
            }

            -1
        }
    }
}

// 3607. 电网维护
pub mod n3607 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn process_queries(c: i32, connections: Vec<Vec<i32>>, queries: Vec<Vec<i32>>) -> Vec<i32> {
        let c = c as usize;
        // 建图
        let mut g = vec![vec![]; c + 1];
        for connection in connections {
            g[connection[0] as usize].push(connection[1] as usize);
            g[connection[1] as usize].push(connection[0] as usize);
        }

        let mut belong = vec![-1i32; c + 1];
        // 每个连通块存一个小根堆：用 Reverse
        let mut heaps: Vec<BinaryHeap<Reverse<usize>>> = Vec::new();

        fn dfs(
            x: usize,
            g: &Vec<Vec<usize>>,
            belong: &mut [i32],
            heap_idx: i32,
            h: &mut BinaryHeap<Reverse<usize>>,
        ) {
            belong[x] = heap_idx;
            h.push(Reverse(x));
            for &y in &g[x] {
                if belong[y] == -1 {
                    dfs(y, g, belong, heap_idx, h);
                }
            }
        }

        for i in 1..=c {
            if belong[i] != -1 {
                continue;
            }
            let mut h = BinaryHeap::new();
            dfs(i, &g, &mut belong, heaps.len() as i32, &mut h);
            heaps.push(h);
        }

        let mut ans = Vec::new();
        let mut offline = vec![false; c + 1];

        for query in queries {
            if query[0] as usize == 2 {
                offline[query[1] as usize] = true;
                continue;
            }
            if !offline[query[1] as usize] {
                ans.push(query[1] as usize as i32);
                continue;
            }
            let h = &mut heaps[belong[query[1] as usize] as usize];
            // 懒删除，弹出已经离线的堆顶
            while let Some(&Reverse(top)) = h.peek() {
                if offline[top] {
                    h.pop();
                } else {
                    break;
                }
            }
            let val = h.peek().map(|Reverse(v)| *v as i32).unwrap_or(-1);
            ans.push(val);
        }
        ans
    }
}

// 3092. 最高频率的 ID
pub mod n3092 {
    use std::collections::{BinaryHeap, HashMap};

    pub fn most_frequent_ids(nums: Vec<i32>, freq: Vec<i32>) -> Vec<i64> {
        // value -> 当前计数
        let mut cnt: HashMap<i32, i64> = HashMap::new();
        // 最大堆：(count, id)，BinaryHeap 本身就是大根堆
        let mut heap = BinaryHeap::new();
        let mut ans = Vec::new();

        for (&x, &f) in nums.iter().zip(freq.iter()) {
            let entry = cnt.entry(x).or_insert(0);
            *entry += f as i64;
            heap.push((*entry, x));

            // 懒删除：堆顶记录和真实计数不一致就弹出旧版本
            while let Some(&(top_cnt, top_id)) = heap.peek() {
                if cnt.get(&top_id).copied() == Some(top_cnt) {
                    break;
                }
                heap.pop();
            }

            ans.push(heap.peek().map(|&(c, _)| c).unwrap_or(0));
        }
        ans
    }
}

// 3408. 设计任务管理器
pub mod n3408 {
    use std::cmp::Ordering;
    use std::collections::{BinaryHeap, HashMap};

    /// 堆元素：优先级、任务id、用户id
    /// BinaryHeap 是大根堆，Ord 决定出堆顺序
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Item {
        priority: i32,
        task_id: i32,
        user_id: i32,
    }

    impl Ord for Item {
        fn cmp(&self, other: &Self) -> Ordering {
            // 优先级高优先；优先级相同，task_id 更大优先
            self.priority
                .cmp(&other.priority)
                .then_with(|| self.task_id.cmp(&other.task_id))
        }
    }

    impl PartialOrd for Item {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    pub struct TaskManager {
        // 真值表：task_id -> (当前优先级, 用户id)
        // 权威来源，堆里的数据只是副本，可能过期
        mp: HashMap<i32, (i32, i32)>,
        // 大根堆，存放各个版本的任务记录（含脏数据）
        heap: BinaryHeap<Item>,
    }

    impl TaskManager {
        pub fn new(tasks: Vec<Vec<i32>>) -> Self {
            let mut mp = HashMap::new();
            let mut heap = BinaryHeap::new();
            for row in tasks {
                let user_id = row[0];
                let task_id = row[1];
                let priority = row[2];
                mp.insert(task_id, (priority, user_id));
                heap.push(Item {
                    priority,
                    task_id,
                    user_id,
                });
            }
            Self { mp, heap }
        }

        /// 新增任务：更新真值表，同时推入堆
        pub fn add(&mut self, user_id: i32, task_id: i32, priority: i32) {
            self.mp.insert(task_id, (priority, user_id));
            self.heap.push(Item {
                priority,
                task_id,
                user_id,
            });
        }

        /// 修改任务优先级：懒修改
        /// 不删除堆里旧记录，只更新真值表 + 压入新记录
        pub fn edit(&mut self, task_id: i32, new_priority: i32) {
            let (_, user_id) = self.mp.get(&task_id).unwrap();
            self.add(*user_id, task_id, new_priority);
        }

        /// 移除任务：懒删除
        /// 不清理堆，直接从真值表移除 key
        pub fn rmv(&mut self, task_id: i32) {
            self.mp.remove(&task_id);
        }

        /// 执行优先级最高任务
        /// 循环弹出堆顶，校验是否和真值表一致，过滤脏数据
        pub fn exec_top(&mut self) -> i32 {
            while let Some(item) = self.heap.pop() {
                // 存在并且记录匹配，才是有效任务
                if let Some(&(p, uid)) = self.mp.get(&item.task_id)
                    && p == item.priority
                    && uid == item.user_id
                {
                    self.rmv(item.task_id);
                    return uid;
                }
                // 不存在（已经删掉）或者记录不匹配：脏数据，跳过
            }
            // 堆空，没有可执行任务
            -1
        }
    }
}

// 2034. 股票价格波动
pub mod n2034 {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    #[derive(Default)]
    pub struct StockPrice {
        // 最小堆：Reverse(价格), 时间戳
        // BinaryHeap 是大根堆，Reverse 用来转成最小堆
        min_heap: BinaryHeap<(Reverse<i32>, i32)>,
        // 最大堆：价格, 时间戳，原生就是大根堆
        max_heap: BinaryHeap<(i32, i32)>,
        // 权威真值表：时间戳 -> 当前最新价格
        // 堆里可能存旧数据，以这个 map 为准
        time_map: std::collections::HashMap<i32, i32>,
        // 记录最大时间戳，current 直接取它
        max_ts: i32,
    }

    impl StockPrice {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn update(&mut self, timestamp: i32, price: i32) {
            // 两个堆都直接 push，懒写入，不清理旧条目
            self.min_heap.push((Reverse(price), timestamp));
            self.max_heap.push((price, timestamp));
            // 更新权威价格，覆盖旧值
            self.time_map.insert(timestamp, price);
            // 更新最大时间戳
            if timestamp > self.max_ts {
                self.max_ts = timestamp;
            }
        }

        pub fn current(&self) -> i32 {
            // 最新时间戳对应的价格
            *self.time_map.get(&self.max_ts).unwrap()
        }

        pub fn maximum(&mut self) -> i32 {
            // 检查堆顶，脏数据持续弹出
            while let Some((p, ts)) = self.max_heap.peek() {
                // 如果堆顶记录和 map 里权威值一致，有效，返回
                if self.time_map.get(ts) == Some(p) {
                    return *p;
                }
                // 不一致：脏数据，弹出丢弃，继续循环
                self.max_heap.pop();
            }
            unreachable!()
        }

        pub fn minimum(&mut self) -> i32 {
            // 检查堆顶，脏数据持续弹出
            while let Some((Reverse(p), ts)) = self.min_heap.peek() {
                // 校验是否是当前有效的价格
                if self.time_map.get(ts) == Some(p) {
                    return *p;
                }
                // 脏数据弹出
                self.min_heap.pop();
            }
            unreachable!()
        }
    }
}

// 3815. 设计拍卖系统
pub mod n3815 {
    use std::collections::{BinaryHeap, HashMap};

    #[derive(Debug, Default)]
    pub struct AuctionSystem {
        // (userId, itemId) -> 当前有效出价
        amount: HashMap<(i32, i32), i32>,
        // itemId -> 大根堆：(bidAmount, userId)
        item_h: HashMap<i32, BinaryHeap<(i32, i32)>>,
    }

    impl AuctionSystem {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn add_bid(&mut self, user_id: i32, item_id: i32, bid_amount: i32) {
            self.amount.insert((user_id, item_id), bid_amount);
            self.item_h
                .entry(item_id)
                .or_default()
                .push((bid_amount, user_id));
        }

        pub fn update_bid(&mut self, user_id: i32, item_id: i32, new_amount: i32) {
            self.add_bid(user_id, item_id, new_amount);
            // 旧的堆条目留在堆里，get_highest_bidder 懒清理
        }

        pub fn remove_bid(&mut self, user_id: i32, item_id: i32) {
            self.amount.remove(&(user_id, item_id));
            // 堆内旧数据保留，后续懒删除
        }

        pub fn get_highest_bidder(&mut self, item_id: i32) -> i32 {
            let Some(heap) = self.item_h.get_mut(&item_id) else {
                return -1;
            };

            // 持续弹出脏数据，直到找到合法堆顶或者堆空
            while let Some((bid_amount, user_id)) = heap.peek() {
                let valid = self
                    .amount
                    .get(&(*user_id, item_id))
                    .map(|&actual| actual == *bid_amount)
                    .unwrap_or(false);
                if valid {
                    return *user_id;
                } else {
                    heap.pop();
                }
            }
            -1
        }
    }
}
