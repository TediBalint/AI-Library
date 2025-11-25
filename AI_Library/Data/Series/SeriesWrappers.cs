using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Series
{
	public partial class Series<IData> : Series<IData, int>
		where IData : IEquatable<IData>
	{
		public Series(List<IData> _data, List<int>? _index = null, string _name = "") : base(_data, _index ??[..Enumerable.Range(0, _data.Count)], _name)
		{
		}

	}
}
