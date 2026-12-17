################################################################################
# Lazily filled caches with lock-free reads and isbits keys (HOST_ISSUES #56)
#
# The planned transforms and the Chebyshev matrices are looked up on every call of the fiber
# stages, often inside threaded loops. Two properties make such a lookup safe there:
# - its key is isbits, so the lookup never puts the key on the heap. A key holding a type or a
#   symbol is a heap object wherever the lookup is not inlined, and whether it is depends on
#   the order its callers were compiled in (#56: 32 bytes per fiber and call);
# - a reader never sees a table being modified: lookups read the current snapshot, which is
#   never modified after it is published; an insert copies it under the lock, adds the entry
#   and publishes the copy (a reader holding the old snapshot still reads a valid table).
# Types and symbols enter keys as their `cache_index`. An insert copies the table: these
# caches hold tens of entries and fill at startup.

"""
    LazyCache{K, V}()

A lazily filled table from keys of the isbits type `K` to values of type `V`, with lock-free
reads (`@cached`).

See also: @cached, cache_index
"""
mutable struct LazyCache{K, V}
    @atomic table::Dict{K, V}
    const lock::ReentrantLock
    function LazyCache{K, V}() where {K, V}
        isbitstype(K) || throw(ArgumentError("LazyCache: the key type $K is not isbits"))
        return new{K, V}(Dict{K, V}(), ReentrantLock())
    end
end

"""
    @cached C key expr

The value of `key` in the LazyCache `C`: on the first lookup `expr`, evaluated under the
cache's lock (once: a concurrent first lookup waits for it and reads it), lock-free afterwards.
The lookup is expanded in place and `expr` is closed over only on a miss, so a lookup that
finds its key allocates nothing whatever `expr` captures and wherever it is compiled.
"""
macro cached(C, key, expr)
    quote
        local c = $(esc(C))
        local k = $(esc(key))
        local v = get((@atomic :acquire c.table), k, nothing)
        v === nothing ? _cached_insert!(() -> $(esc(expr)), c, k) : v
    end
end
@noinline function _cached_insert!(build, C::LazyCache{K, V}, key::K) where {K, V}
    @lock C.lock begin
        v = get((@atomic :acquire C.table), key, nothing)
        v === nothing || return v
        v = convert(V, build())
        t = copy(@atomic :acquire C.table)      # read again: a build may insert into this cache itself
        t[key] = v
        @atomic :release C.table = t
        return v
    end
end

# The indices of types and symbols, compared by identity (each type and symbol is unique), in
# the same snapshot scheme.
mutable struct _CacheIndexTable
    @atomic table::IdDict{Any, Int}
    const lock::ReentrantLock
end
const _CACHE_INDEX = _CacheIndexTable(IdDict{Any, Int}(), ReentrantLock())

"""
    cache_index(x::Union{Type, Symbol}) -> Int

A positive integer standing for the type or symbol `x` in the keys of a LazyCache: the same
for `x` throughout the session, different for different `x`.

See also: LazyCache
"""
@inline function cache_index(x::Union{Type, Symbol})
    i = get((@atomic :acquire _CACHE_INDEX.table), x, 0)
    i > 0 && return i
    return _cache_index_insert!(x)
end
@noinline function _cache_index_insert!(x)
    @lock _CACHE_INDEX.lock begin
        t = @atomic :acquire _CACHE_INDEX.table
        i = get(t, x, 0)
        i > 0 && return i
        t = copy(t)
        i = t[x] = length(t) + 1
        @atomic :release _CACHE_INDEX.table = t
        return i
    end
end
