using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Series
{
	public partial class Series
	{
		public Series apply(Func<double, double> func, bool inplace = false)
		{
			if (inplace)
			{
				for (int i = 0; i < Count; i++) data[i] = func(data[i]);
				return this;
			}
			List<double> _data = new List<double>(Count);
			for(int i = 0; i < Count; i++) _data.Add(func(data[i]));
			return new Series(_data);
		}

	}
}
