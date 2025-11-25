using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Series
{
	public partial class Series<TData, TIndex>
		where TData : IEquatable<TData>
		where TIndex : IEquatable<TIndex>
	{
		public Series<TData, TIndex> iloc(int idx)
		{
			return new Series<TData, TIndex>([data[idx]], [index[idx]]);
		}
		public Series<TData, TIndex> iloc(string idxs)
		{
			int getSecondChar(string str)
			{
				int b = Count;
				if (int.TryParse(str, out int _b)) b = _b;
				else if (!str.Contains(",") || !str.Contains(":")) throw new Exception($"Invalid character in iloc(string): {str}");
				return b;
			}
			string[] idx_data = idxs.Split(';');
			if (idx_data.Length == 1) return iloc(int.Parse(idx_data[0]));

			else if (idx_data.Length == 2)
			{
				int a = int.Parse(idx_data[0]);
				int b = getSecondChar(idx_data[1]);
				return iloc(Enumerable.Range(a, b).ToList());
			}
			else if (idx_data.Length == 3)
			{
				int a = int.Parse(idx_data[0]);
				int b = getSecondChar(idx_data[1]);
				int c = int.Parse(idx_data[2]);
				List<int> _idxs = new List<int>();
				for (int i = a; i < b; i += c) _idxs.Add(i);
				return iloc(_idxs);
			}
			else throw new Exception($"Inavalid expression in iloc(string): {idxs}");
		}
		public Series<TData, TIndex> iloc(List<int> idx)
		{
			List<TData> _data = new List<TData>();
			List<TIndex> _index = new List<TIndex>();
			foreach (int _idx in idx)
			{
				_data.Add(data[_idx]);
				_index.Add(index[_idx]);
			}
			return new Series<TData, TIndex>(_data, _index);
		}
		public Series<TData, TIndex> loc(TData value)
		{
			List<TData> _data = new List<TData>();
			List<TIndex> _index = new List<TIndex>();
			for (int i = 0; i < Count; i++)
			{
				if (data[i]!.Equals(value))
				{
					_data.Add(data[i]);
					_index.Add(index[i]);
				}
			}
			return new Series<TData, TIndex>(_data, _index);
		}
		public Series<TData, TIndex> loc(HashSet<TIndex> idxs)
		{
			List<TData> _data = new List<TData>();
			List<TIndex> _index = new List<TIndex>();
			for (int i = 0; i < Count; i++)
			{
				if (idxs.Contains(_index[i]))
				{
					_data.Add(data[i]);
					_index.Remove(index[i]);
				}
			}
			return new Series<TData, TIndex>(_data, _index);
		}
		public Series<TData, TIndex> loc(IEnumerable<TIndex> idxs)
		{
			return loc(idxs.ToHashSet());
		}
		public Series<TData, TIndex> loc(List<bool> true_labels)
		{
			Debug.Assert(Count == true_labels.Count, "Data size is not the same as true_labels size in loc(List<bool>)");
			List<TData> _data = new List<TData>();
			List<TIndex> _index = new List<TIndex>();
			for (int i = 0; i < Count; i++)
			{
				if (true_labels[i])
				{
					_data.Add(data[i]);
					_index.Remove(index[i]);
				}
			}
			return new Series<TData, TIndex>(_data, _index);
		}
        public List<TData> unique() => data.ToHashSet().ToList();

	}
}
