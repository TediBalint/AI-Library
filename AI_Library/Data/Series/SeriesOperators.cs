using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Series
{
	public partial class Series<TData, TIndex>
	where TIndex : IEquatable<TIndex>
	where TData : IEquatable<TData>
	{

		public static Series<TData> operator +(Series<TData, TIndex> curr, Series<TData, TIndex> other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			List<TData> _data = [.. curr.data];
			for (int i = 0; i < curr.Count; i++) _data[i] += (dynamic)other.data[i];
			return new Series<TData>(_data);
		}

		public static Series<TData> operator -(Series<TData, TIndex> curr, Series<TData, TIndex> other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			List<TData> _data = [.. curr.data];
			for (int i = 0; i < curr.Count; i++) _data[i] -= (dynamic)other.data[i];
			return new Series<TData>(_data);
		}

		public static Series<TData> operator *(Series<TData, TIndex> curr, Series<TData, TIndex> other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			List<TData> _data = [.. curr.data];
			for (int i = 0; i < curr.Count; i++) _data[i] *= (dynamic)other.data[i];
			return new Series<TData>(_data);
		}

		public static Series<TData> operator /(Series<TData, TIndex> curr, Series<TData, TIndex> other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			List<TData> _data = [.. curr.data];
			for (int i = 0; i < curr.Count; i++) _data[i] /= (dynamic)other.data[i];
			return new Series<TData>(_data);
		}

		public static Series<TData> operator +(Series<TData, TIndex> curr, double num)
		{
			List<TData> _data = [.. curr.data];
			for (int i = 0; i < curr.Count; i++) _data[i] = (TData)((dynamic)_data[i] + num) ;
			return new Series<TData>(_data);
		}
		public static Series<TData> operator +(double num, Series<TData, TIndex> curr)
		{
			return num + curr;
		}
		public static Series<TData> operator -(Series<TData, TIndex> curr, double num)
		{
			return curr + (-num);
		}
		public static Series<TData> operator -(double num, Series<TData, TIndex> curr)
		{
			List<TData> _data = [.. curr.data];
			for (int i = 0; i < curr.Count; i++) _data[i] = (TData)(num-(dynamic)_data[i]);
			return new Series<TData>(_data);
		}
		public static Series<TData> operator *(Series<TData, TIndex> curr, double num)
		{
			List<TData> _data = [.. curr.data];
			for (int i = 0; i < curr.Count; i++) _data[i] = (TData)(num * (dynamic)_data[i]);
			return new Series<TData>(_data);
		}
		public static Series<TData> operator *(double num, Series<TData, TIndex> curr)
		{
			return curr * num;
		}
		public static Series<TData> operator /(Series<TData, TIndex> curr, double num)
		{
			return curr * (1 / num);
		}
		public static Series<TData> operator /(double num, Series<TData, TIndex> curr)
		{
			List<TData> _data = [.. curr.data];
			for (int i = 0; i < curr.Count; i++) _data[i] = (TData)(num / (dynamic)_data[i]);
			return new Series<TData>(_data);
		}

	}

}
