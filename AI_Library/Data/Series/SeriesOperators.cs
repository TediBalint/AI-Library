using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Series
{
	public partial class Series
	{

		public static Series operator +(Series curr, Series other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(curr.data[i] + other.data[i]);
			return new Series(_data);
		}
		public static Series operator *(Series curr, Series other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(curr.data[i] * other.data[i]);
			return new Series(_data);
		}

		public static Series operator /(Series curr, Series other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(curr.data[i] / other.data[i]);
			return new Series(_data);
		}
		public static Series operator %(Series curr, Series other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(curr.data[i] % other.data[i]);
			return new Series(_data);
		}
		public static Series operator -(Series curr, Series other)
		{
			return curr + (-other);
		}
		public static double operator ^(Series curr, Series other)
		{
			Debug.Assert(curr.Count == other.Count, "Series lengths must match");
			double output = 0;
			for (int i = 0; i < curr.Count; i++) output += curr.data[i] * other.data[i];
			return output;
		}
		public static Series operator +(Series curr, double num)
		{
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(curr.data[i] + num);
			return new Series(_data);
		}
		public static Series operator +(double num, Series curr)
		{
			return curr + num;
		}
		public static Series operator %(Series curr, double num)
		{
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(curr.data[i] % num);
			return new Series(_data);
		}
		public static Series operator %(double num, Series curr)
		{
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(num % curr.data[i]);
			return new Series(_data);
		}
		public static Series operator -(Series curr, double num)
		{
			return curr + (-num);
		}
		
		public static Series operator -(double num, Series curr)
		{
			return -curr + num;
		}
		public static Series operator *(Series curr, double num)
		{
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(curr.data[i] * num);
			return new Series(_data);
		}
		public static Series operator *(double num, Series curr)
		{
			return curr * num;
		}
		public static Series operator /(Series curr, double num)
		{
			return curr * (1 / num);
		}
		public static Series operator /(double num, Series curr)
		{
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(num / curr.data[i]);
			return new Series(_data);
		}
		public static Series operator -(Series curr)
		{
			List<double> _data = new List<double>(curr.Count);
			for (int i = 0; i < curr.Count; i++) _data.Add(-curr.data[i]);
			return new Series(_data);
		}
		

	}

}
